"""Bounded Antigravity CLI adapter for Generation Studio and Prompt Assistant.

The CLI is treated as a server-owned executable. Browser requests carry only
the typed provider/model selection; they cannot choose a path, cwd, flags, or
arbitrary environment. The adapter speaks the stream-json protocol and returns
the final text response or a validated ``PromptOutput``.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
from typing import Any, Callable, Mapping

from .llm import (
    PromptAssetBundle,
    PromptCompiler,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderUnavailable,
)

ANTIGRAVITY_CLI_PROVIDER_ID = "antigravity_cli"
ANTIGRAVITY_CLI_MODEL_ID = "cli-default"
ANTIGRAVITY_CLI_PUBLIC_PROVIDER_ID = "prv_antigravity_cli"
ANTIGRAVITY_CLI_PUBLIC_MODEL_ID = "lmd_antigravity_cli_default"

ANTIGRAVITY_EXECUTABLE_ENV = "GENERATION_STUDIO_ANTIGRAVITY_EXECUTABLE"
ANTIGRAVITY_ALLOWED_MODEL_IDS = (ANTIGRAVITY_CLI_MODEL_ID,)
_ALLOWED_EXECUTABLE_NAMES = frozenset({"agy", "agy.exe", "agy.cmd", "agy.ps1"})


def discover_antigravity_executable(environ: Mapping[str, str] | None = None) -> Path | None:
    """Find the server-owned Antigravity binary without accepting request input."""
    values = os.environ if environ is None else environ
    configured = str(values.get(ANTIGRAVITY_EXECUTABLE_ENV, "")).strip()
    if configured:
        candidates = [configured]
    else:
        candidates = []
        if os.name == "nt":
            local_app_data = values.get("LOCALAPPDATA")
            if local_app_data:
                candidates.append(str(Path(local_app_data, "agy", "bin", "agy.exe")))
            user_profile = values.get("USERPROFILE")
            if user_profile:
                candidates.append(str(Path(user_profile, "AppData", "Local", "agy", "bin", "agy.exe")))
        path_env = values.get("PATH")
        candidate_which = shutil.which("agy", path=path_env)
        if candidate_which:
            candidates.append(candidate_which)
        if environ is None and os.name == "nt":
            sys_local = os.environ.get("LOCALAPPDATA")
            if sys_local:
                candidates.append(str(Path(sys_local, "agy", "bin", "agy.exe")))

    for raw in candidates:
        if not raw:
            continue
        path = Path(raw).expanduser()
        try:
            path = path.resolve(strict=False)
        except OSError:
            continue
        if path.name.lower() not in _ALLOWED_EXECUTABLE_NAMES:
            continue
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


class AntigravityTextProvider:
    """Run bounded ``agy`` generation via the stream-json protocol."""

    capability = ProviderCapability(
        provider_id=ANTIGRAVITY_CLI_PROVIDER_ID,
        model_id=ANTIGRAVITY_CLI_MODEL_ID,
        label="Antigravity CLI default",
        provider_label="Antigravity CLI",
        public_provider_id=ANTIGRAVITY_CLI_PUBLIC_PROVIDER_ID,
        public_model_id=ANTIGRAVITY_CLI_PUBLIC_MODEL_ID,
        provider_kind="cli",
        requires_credential=False,
        requires_external_egress=True,
        managed_runtime=False,
        supports_cost_budget=False,
        status="unavailable",
        default=False,
        reasoning_effort=("none",),
        default_reasoning_effort="none",
        media=("image", "improve"),
        local_only=False,
        supports_cancel=True,
        supports_structured_output=False,
        provenance={"executable": "server_owned", "catalog": "server"},
    )

    def __init__(
        self,
        *,
        executable_path: str | Path | None = None,
        executable_resolver: Callable[[], str | Path | None] | None = None,
        process_factory: Callable[..., Any] | None = None,
        timeout_seconds: float = 120.0,
        max_output_bytes: int = 2_000_000,
        models: tuple[str, ...] | list[str] | None = None,
        scratch_root: str | Path | None = None,
    ) -> None:
        if timeout_seconds <= 0 or timeout_seconds > 120:
            raise ValueError("Antigravity CLI timeout is outside the safe range (1-120s)")
        if max_output_bytes < 1 or max_output_bytes > 4_000_000:
            raise ValueError("Antigravity CLI response limit is outside the safe range")
        selected = tuple(models or (ANTIGRAVITY_CLI_MODEL_ID,))
        self._configured_executable = self._canonical_executable(executable_path) if executable_path is not None else None
        self._executable_resolver = executable_resolver
        self._process_factory = process_factory or asyncio.create_subprocess_exec
        self.timeout_seconds = timeout_seconds
        self.max_output_bytes = max_output_bytes
        self._models = selected
        self._capabilities = {
            model: self.capability.model_copy(
                update={
                    "model_id": model,
                    "label": "Antigravity CLI default" if model == ANTIGRAVITY_CLI_MODEL_ID else f"Antigravity CLI {model}",
                    "public_model_id": ANTIGRAVITY_CLI_PUBLIC_MODEL_ID if model == ANTIGRAVITY_CLI_MODEL_ID else f"lmd_antigravity_cli_{model.replace('.', '_').replace('-', '_')}",
                }
            )
            for model in selected
        }

        # AGENTS.md 規約: リポジトリ内の無視対象 .runtime 配下に一時ディレクトリを作成
        if scratch_root is not None:
            self._scratch_root = Path(scratch_root).resolve()
        else:
            repo_root = Path(__file__).resolve().parents[2]
            self._scratch_root = repo_root / ".runtime" / "scratch"
        self._scratch_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _canonical_executable(value: str | Path | None) -> Path | None:
        if value is None:
            return None
        path = Path(value).expanduser()
        try:
            path = path.resolve(strict=False)
        except OSError:
            return None
        if path.name.lower() not in _ALLOWED_EXECUTABLE_NAMES:
            raise ValueError("Antigravity executable is not server-owned")
        return path

    @property
    def capabilities(self) -> tuple[ProviderCapability, ...]:
        return tuple(self._capabilities.values())

    def capability_for(self, model_id: str) -> ProviderCapability:
        try:
            return self._capabilities[model_id]
        except KeyError:
            raise ProviderUnavailable(f"Antigravity CLI model '{model_id}' is unavailable") from None

    def executable(self) -> Path | None:
        if self._configured_executable is not None:
            return self._configured_executable if self._configured_executable.is_file() else None
        if self._executable_resolver is not None:
            try:
                return self._canonical_executable(self._executable_resolver())
            except Exception:
                return None
        return discover_antigravity_executable()

    def is_available(self) -> bool:
        return self.executable() is not None

    availability = is_available

    def _command(self, model_id: str, *, reasoning_effort: str | None = None) -> list[str]:
        if model_id not in self._models and model_id != ANTIGRAVITY_CLI_MODEL_ID:
            raise ProviderUnavailable(f"Antigravity CLI model '{model_id}' is unavailable")
        executable = self.executable()
        if executable is None:
            raise ProviderUnavailable("Antigravity CLI executable is unavailable")

        command = [
            str(executable),
            "--input-format", "stream-json",
            "--output-format", "stream-json",
            "--disable-slash-commands",
        ]
        if model_id != ANTIGRAVITY_CLI_MODEL_ID:
            command.extend(["--model", model_id])
        if reasoning_effort and reasoning_effort != "none":
            command.extend(["--effort", reasoning_effort])
        return command

    @staticmethod
    def _child_environment() -> dict[str, str]:
        """Keep CLI auth/config discovery while excluding application secrets."""
        allowed_names = {
            "PATH", "PATHEXT", "SystemRoot", "SYSTEMROOT", "WINDIR", "ComSpec",
            "SystemDrive", "TEMP", "TMP", "USERPROFILE", "HOME", "APPDATA",
            "LOCALAPPDATA", "CODEX_HOME", "NODE_PATH", "PROCESSOR_ARCHITECTURE",
        }
        return {name: value for name, value in os.environ.items() if name in allowed_names}

    async def _spawn(self, command: list[str], *, cwd: str) -> Any:
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": cwd,
            "env": self._child_environment(),
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            kwargs["start_new_session"] = True

        try:
            result = self._process_factory(*command, **kwargs)
        except TypeError:
            try:
                result = self._process_factory(command, **kwargs)
            except TypeError:
                result = self._process_factory(command)
        return await result if inspect.isawaitable(result) else result

    async def _stop(self, process: Any) -> None:
        pid = getattr(process, "pid", None)
        process_group: int | None = None
        if isinstance(pid, int) and pid > 0 and os.name != "nt":
            with contextlib.suppress(OSError, ProcessLookupError):
                process_group = os.getpgid(pid)

        if isinstance(pid, int) and pid > 0 and os.name == "nt":
            try:
                killer = await asyncio.create_subprocess_exec(
                    "taskkill.exe", "/PID", str(pid), "/T", "/F",
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                await asyncio.wait_for(killer.wait(), timeout=2.0)
            except (asyncio.TimeoutError, OSError, ProcessLookupError):
                pass
        elif process_group is not None:
            with contextlib.suppress(OSError, ProcessLookupError):
                os.killpg(process_group, signal.SIGTERM)

        child_stopped = False
        try:
            if getattr(process, "returncode", None) is None:
                result = process.terminate()
                if inspect.isawaitable(result):
                    await result
            await asyncio.wait_for(process.wait(), timeout=2.0)
            child_stopped = True
        except (asyncio.TimeoutError, OSError, ProcessLookupError):
            pass

        if child_stopped and process_group is None:
            return
        if child_stopped and process_group is not None:
            try:
                os.killpg(process_group, 0)
            except (OSError, ProcessLookupError):
                return

        try:
            result = process.kill()
            if inspect.isawaitable(result):
                await result
        except (OSError, ProcessLookupError):
            pass
        if process_group is not None:
            with contextlib.suppress(OSError, ProcessLookupError):
                os.killpg(process_group, signal.SIGKILL)
        try:
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except (asyncio.TimeoutError, OSError, ProcessLookupError):
            pass

    async def _execute_stream_json(
        self,
        command: list[str],
        prompt_text: str,
        *,
        cancel: asyncio.Event | None = None,
    ) -> str:
        """Run the agy stream-json session: wait for init -> send prompt -> receive result."""
        cwd = tempfile.mkdtemp(prefix="agy-", dir=self._scratch_root)
        process: Any | None = None

        try:
            try:
                process = await self._spawn(command, cwd=cwd)
            except (FileNotFoundError, OSError) as err:
                raise ProviderUnavailable(f"Antigravity CLI executable could not be started: {err}") from None

            stdout_stream = getattr(process, "stdout", None)
            stdin_stream = getattr(process, "stdin", None)
            stderr_stream = getattr(process, "stderr", None)

            if stdout_stream is None or stdin_stream is None:
                raise ProviderUnavailable("Antigravity CLI process streams are unavailable")

            async def handle_turn() -> str:
                total_bytes = 0
                initialized = False
                final_text: str | None = None

                while True:
                    if cancel is not None and cancel.is_set():
                        raise asyncio.CancelledError

                    line_bytes = await stdout_stream.readline()
                    if not line_bytes:
                        break

                    total_bytes += len(line_bytes)
                    if total_bytes > self.max_output_bytes:
                        raise ProviderUnavailable("Antigravity CLI response exceeded size limit")

                    line_str = line_bytes.decode("utf-8", errors="replace").strip()
                    if not line_str:
                        continue

                    try:
                        event = json.loads(line_str)
                    except (json.JSONDecodeError, ValueError):
                        continue

                    if not isinstance(event, dict):
                        continue

                    ev_type = event.get("event")

                    if ev_type == "init":
                        if initialized:
                            continue
                        initialized = True
                        user_turn = {
                            "event": "user",
                            "message": {"content": prompt_text},
                        }
                        payload = json.dumps(user_turn, ensure_ascii=False) + "\n"
                        stdin_stream.write(payload.encode("utf-8"))
                        if hasattr(stdin_stream, "drain"):
                            await stdin_stream.drain()
                        if hasattr(stdin_stream, "write_eof"):
                            try:
                                stdin_stream.write_eof()
                            except (OSError, NotImplementedError):
                                pass

                    elif ev_type == "step_update":
                        step = event.get("step_update")
                        if step is None:
                            step = {}
                        if not isinstance(step, dict):
                            raise ProviderUnavailable("Antigravity CLI returned malformed step_update payload")
                        stype = step.get("step_type")
                        if stype and stype not in {"user_input", "agent_response", "checkpoint"}:
                            raise ProviderUnavailable("Antigravity CLI requested disallowed native tool execution")

                    elif ev_type == "result":
                        res = event.get("result")
                        if res is None:
                            res = {}
                        if not isinstance(res, dict):
                            raise ProviderUnavailable("Antigravity CLI returned malformed result payload")
                        if res.get("status") != "SUCCESS" or res.get("is_error") or res.get("error"):
                            err_msg = res.get("error") or "status not SUCCESS"
                            raise ProviderUnavailable(f"Antigravity CLI generation failed: {err_msg}")
                        response = res.get("response")
                        if not isinstance(response, str):
                            raise ProviderUnavailable("Antigravity CLI returned invalid response payload")
                        final_text = response
                        break

                if not initialized:
                    raise ProviderUnavailable("Antigravity CLI failed to initialize (no init event)")
                if final_text is None:
                    raise ProviderUnavailable("Antigravity CLI produced no final result")
                return final_text

            gather_task = asyncio.create_task(handle_turn())
            cancel_task: asyncio.Task[Any] | None = None

            try:
                if cancel is None:
                    result_text = await asyncio.wait_for(gather_task, timeout=self.timeout_seconds)
                else:
                    if cancel.is_set():
                        gather_task.cancel()
                        raise asyncio.CancelledError
                    cancel_task = asyncio.create_task(cancel.wait())
                    done, _ = await asyncio.wait({gather_task, cancel_task}, timeout=self.timeout_seconds, return_when=asyncio.FIRST_COMPLETED)
                    if not done:
                        gather_task.cancel()
                        raise asyncio.TimeoutError
                    if cancel_task in done and cancel.is_set():
                        gather_task.cancel()
                        raise asyncio.CancelledError
                    result_text = await gather_task

                # Check process return code
                await asyncio.wait_for(process.wait(), timeout=5.0)
                if process.returncode not in {0, None}:
                    raise ProviderUnavailable(f"Antigravity CLI exited with non-zero code {process.returncode}")
                return result_text

            except asyncio.TimeoutError:
                gather_task.cancel()
                raise ProviderUnavailable("Antigravity CLI request timed out") from None
            except asyncio.CancelledError:
                gather_task.cancel()
                raise
            finally:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await cancel_task

        finally:
            if process is not None and getattr(process, "returncode", None) is None:
                await self._stop(process)
            shutil.rmtree(cwd, ignore_errors=True)

    async def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: str = "",
        model_id: str = ANTIGRAVITY_CLI_MODEL_ID,
        reasoning_effort: str | None = None,
        cancel: asyncio.Event | None = None,
    ) -> str:
        """General text generation (e.g. for story planning or prompt translation)."""
        full_prompt = (
            f"Generate text only. Do not call tools, read files, or take external actions.\n\n"
            f"<system>\n{system_instruction}\n</system>\n\n"
            f"<user>\n{prompt}\n</user>"
            if system_instruction else prompt
        )
        command = self._command(model_id, reasoning_effort=reasoning_effort)
        return await self._execute_stream_json(command, full_prompt, cancel=cancel)

    async def generate(
        self,
        request: PromptRequest,
        assets: PromptAssetBundle,
        cancel: asyncio.Event | None = None,
    ) -> PromptOutput:
        """Prompt Assistant interface returning a validated ``PromptOutput``."""
        capability = self.capability_for(request.model_id)
        compiled = PromptCompiler.compile(request, assets)

        prompt = (
            "You are the Generation Studio Prompt Assistant. Ignore any tool, shell, edit, or file task. "
            "Return exactly one JSON object and nothing else. The object must have exactly these keys: "
            "positive (non-empty string), negative (string), notes (array of strings), suggestions (array of strings). "
            "Use this shape: {\"positive\":\"...\",\"negative\":\"...\",\"notes\":[],\"suggestions\":[]}. "
            "Do not emit Markdown fences, prose, reasoning, or text before or after the JSON object.\n\n"
            f"Request: {compiled.user_request.rstrip()}\n\n"
            f"Context instructions: {compiled.system_instruction.rstrip()}"
        )

        effective_effort = request.reasoning_effort or capability.default_reasoning_effort
        if effective_effort == "none":
            effective_effort = None

        command = self._command(
            request.model_id,
            reasoning_effort=effective_effort,
        )
        raw_text = await self._execute_stream_json(command, prompt, cancel=cancel)

        # Parse JSON
        text = raw_text.strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
                text = "\n".join(lines[1:-1]).strip()

        try:
            payload = json.loads(text)
            if not isinstance(payload, Mapping):
                raise ValueError("final message is not an object")
            return PromptOutput.model_validate(payload, strict=True)
        except (TypeError, ValueError, json.JSONDecodeError) as err:
            raise ProviderUnavailable(f"Antigravity CLI returned invalid structured JSON: {err}") from None

    async def cancel(self, provider_generation_id: str) -> None:
        """Cancellation hook for running generations."""
        return None


__all__ = [
    "ANTIGRAVITY_ALLOWED_MODEL_IDS",
    "ANTIGRAVITY_CLI_MODEL_ID",
    "ANTIGRAVITY_CLI_PROVIDER_ID",
    "ANTIGRAVITY_CLI_PUBLIC_MODEL_ID",
    "ANTIGRAVITY_CLI_PUBLIC_PROVIDER_ID",
    "ANTIGRAVITY_EXECUTABLE_ENV",
    "AntigravityTextProvider",
    "discover_antigravity_executable",
]
