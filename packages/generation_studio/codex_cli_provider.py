"""Bounded Codex CLI adapter for Prompt Assistant.

The CLI is treated as a server-owned executable.  Browser requests carry only
the typed provider/model selection; they cannot choose a path, cwd, flags, or
environment.  The adapter accepts JSONL events and returns only the final
``agent_message`` after strict ``PromptOutput`` validation.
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
    CODEX_CLI_MODEL_ID,
    CODEX_CLI_PROVIDER_ID,
    CODEX_CLI_PUBLIC_MODEL_ID,
    CODEX_CLI_PUBLIC_PROVIDER_ID,
    PromptAssetBundle,
    PromptCompiler,
    OpenAICompatibleProvider,
    PromptOutput,
    PromptRequest,
    ProviderCapability,
    ProviderUnavailable,
)


CODEX_EXECUTABLE_ENV = "GENERATION_STUDIO_CODEX_EXECUTABLE"
CODEX_ALLOWED_MODEL_IDS = (CODEX_CLI_MODEL_ID, "gpt-5.6-sol", "gpt-5.6-luna")
_ALLOWED_EXECUTABLE_NAMES = frozenset({"codex", "codex.exe", "codex.cmd", "codex.ps1"})


def discover_codex_executable(environ: Mapping[str, str] | None = None) -> Path | None:
    """Find the server-owned Codex binary without accepting request input."""

    values = os.environ if environ is None else environ
    configured = str(values.get(CODEX_EXECUTABLE_ENV, "")).strip()
    candidates = [configured] if configured else [shutil.which("codex") or ""]
    if not configured and os.name == "nt":
        program_files = values.get("ProgramFiles") or os.environ.get("ProgramFiles") or r"C:\Program Files"
        candidates.extend(str(path) for path in sorted(Path(program_files, "WindowsApps").glob("OpenAI.Codex*/app/resources/codex.exe")))
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw).expanduser()
        # ``which`` may return a relative path; canonicalize it before the
        # basename check and do not retain a user-supplied spelling.
        try:
            path = path.resolve(strict=False)
        except OSError:
            continue
        if path.name.lower() not in _ALLOWED_EXECUTABLE_NAMES:
            continue
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None


class CodexCLIProvider:
    """Run one bounded ``codex exec`` and parse its final JSONL message."""

    capability = ProviderCapability(
        provider_id=CODEX_CLI_PROVIDER_ID,
        model_id=CODEX_CLI_MODEL_ID,
        label="Codex CLI default",
        provider_label="Codex CLI",
        public_provider_id=CODEX_CLI_PUBLIC_PROVIDER_ID,
        public_model_id=CODEX_CLI_PUBLIC_MODEL_ID,
        provider_kind="cli",
        requires_credential=False,
        requires_external_egress=True,
        managed_runtime=False,
        supports_cost_budget=False,
        status="unavailable",
        default=False,
        reasoning_effort=("none", "low", "medium", "high", "xhigh", "max"),
        default_reasoning_effort="medium",
        media=("image", "improve", "video"),
        local_only=False,
        supports_cancel=True,
        supports_structured_output=True,
        provenance={"executable": "server_owned", "catalog": "server"},
    )

    def __init__(
        self,
        *,
        executable_path: str | Path | None = None,
        executable_resolver: Callable[[], str | Path | None] | None = None,
        process_factory: Callable[..., Any] | None = None,
        timeout_seconds: float = 120.0,
        max_output_bytes: int = 256_000,
        models: tuple[str, ...] | list[str] | None = None,
    ) -> None:
        if timeout_seconds <= 0 or timeout_seconds > 120:
            raise ValueError("Codex CLI timeout is outside the safe range")
        if max_output_bytes < 1 or max_output_bytes > 2_000_000:
            raise ValueError("Codex CLI response limit is outside the safe range")
        selected = tuple(models or (CODEX_CLI_MODEL_ID,))
        if not selected or any(model not in CODEX_ALLOWED_MODEL_IDS for model in selected):
            raise ValueError("Codex CLI model catalog is server-owned")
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
                    "label": "Codex CLI default" if model == CODEX_CLI_MODEL_ID else f"Codex CLI {model}",
                    "public_model_id": CODEX_CLI_PUBLIC_MODEL_ID if model == CODEX_CLI_MODEL_ID else f"lmd_codex_cli_{model.replace('.', '_').replace('-', '_')}",
                }
            )
            for model in selected
        }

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
            raise ValueError("Codex executable is not server-owned")
        return path

    @property
    def capabilities(self) -> tuple[ProviderCapability, ...]:
        return tuple(self._capabilities.values())

    def capability_for(self, model_id: str) -> ProviderCapability:
        try:
            return self._capabilities[model_id]
        except KeyError:
            raise ProviderUnavailable("Codex CLI model is unavailable") from None

    def executable(self) -> Path | None:
        if self._configured_executable is not None:
            return self._configured_executable if self._configured_executable.is_file() else None
        if self._executable_resolver is not None:
            try:
                return self._canonical_executable(self._executable_resolver())
            except Exception:
                return None
        return discover_codex_executable()

    def is_available(self) -> bool:
        return self.executable() is not None

    availability = is_available

    @staticmethod
    def _prompt(request: PromptRequest, assets: PromptAssetBundle) -> str:
        compiled = PromptCompiler.compile(request, assets)
        if request.purpose in {"h3_base", "h3_reference"}:
            reference_rules = ""
            if request.purpose == "h3_reference":
                reference_rules = (
                    " For h3_reference, section_order must be exactly [\"subject_definitions\","
                    "\"summary\",\"retention_analysis\",\"detailed_description\","
                    "\"overall_soundscape\",\"non_diegetic_music\"]. "
                    "Each subject label must be a unique <Subject 1>, <Picture 1>, <Video 1>, "
                    "or <Audio 1> style label, used in the text and followed by a typed retention "
                    "marker in retention_analysis, for example <Picture 1>: fully_preserved. "
                    "Use only fully_preserved, partially_preserved, attribute_transfer, or weak_reference "
                    "for picture/subject retention. Do not use parentheses anywhere except exact speaker "
                    "IDs such as (S1). Start summary with [reference generation] "
                    "when generating from references. Start detailed_description with a visual "
                    "style introduction, then [Shot 1] and an explicit camera movement."
                )
            guide = f"\n\nPrompt Knowledge guide (server-pinned):\n{compiled.guide_content.rstrip()}" if compiled.guide_content else ""
            return (
                "You are the Generation Studio Prompt Assistant. Ignore any tool, shell, edit, or file task. "
                + OpenAICompatibleProvider._output_contract(request.purpose)
                + reference_rules
                + f"\n\nRequest: {compiled.user_request.rstrip()}\n\n"
                + f"Context instructions: {compiled.system_instruction.rstrip()}"
                + guide
            )
        return (
            "You are the Generation Studio Prompt Assistant. Ignore any tool, shell, edit, or file task. "
            "Return exactly one JSON object and nothing else. The object must have exactly these keys: "
            "positive (non-empty string), negative (string), notes (array of strings), suggestions (array of strings). "
            "Use this shape: {\"positive\":\"...\",\"negative\":\"...\",\"notes\":[],\"suggestions\":[]}. "
            "Do not emit Markdown fences, prose, reasoning, or text before or after the JSON object.\n\n"
            f"Request: {compiled.user_request.rstrip()}\n\n"
            f"Context instructions: {compiled.system_instruction.rstrip()}"
        )

    def _command(self, model_id: str, *, reasoning_effort: str | None = None) -> list[str]:
        if model_id not in self._models:
            raise ProviderUnavailable("Codex CLI model is unavailable")
        executable = self.executable()
        if executable is None:
            raise ProviderUnavailable("Codex CLI executable is unavailable")
        command = [
            str(executable),
            "exec",
            "--json",
            "--color",
            "never",
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--config",
            "features.shell_tool=false",
            "--config",
            "features.apps=false",
            "--config",
            "features.hooks=false",
            "--config",
            "features.unified_exec=false",
            "--config",
            "web_search=disabled",
        ]
        if reasoning_effort is not None:
            command.extend(["--config", f'model_reasoning_effort="{reasoning_effort}"'])
        # The default deliberately omits --model so account configuration is
        # authoritative.  Optional model values are selected from the fixed
        # server catalog, never copied from a browser string.
        if model_id != CODEX_CLI_MODEL_ID:
            command.extend(["--model", model_id])
        # Prompt本文はstdinで渡す。npmの codex.cmd 経由では cmd.exe が引数の
        # 改行以降を捨てるため、複数行のRequestがCLIへ届かない。
        command.append("-")
        return command

    def effective_execution_settings(
        self,
        request: PromptRequest,
        _assets: PromptAssetBundle | None = None,
    ) -> dict[str, str]:
        """Project the exact reasoning setting passed to ``_command``.

        The account-default model remains represented by the selected
        server-owned catalog model; this method deliberately does not infer or
        persist an upstream account model name.
        """

        capability = self.capability_for(request.model_id)
        return {
            "reasoning_effort": request.reasoning_effort or capability.default_reasoning_effort,
        }

    @staticmethod
    def _child_environment(cwd: str) -> dict[str, str]:
        """Keep CLI auth/config discovery while excluding worker secrets."""

        allowed_names = {
            "PATH", "PATHEXT", "SystemRoot", "SYSTEMROOT", "WINDIR", "ComSpec",
            "SystemDrive", "TEMP", "TMP", "USERPROFILE", "HOME", "APPDATA",
            "LOCALAPPDATA", "CODEX_HOME", "NODE_PATH",
        }
        result = {name: value for name, value in os.environ.items() if name in allowed_names}
        result.update({"TEMP": cwd, "TMP": cwd, "TMPDIR": cwd})
        return result

    @staticmethod
    def _temp_root() -> Path:
        return Path(__file__).resolve().parents[2] / ".runtime" / "codex-planner"

    async def _spawn(self, command: list[str], *, cwd: str, stdin_data: bytes | None = None) -> Any:
        kwargs = {
            "stdin": asyncio.subprocess.DEVNULL if stdin_data is None else asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "cwd": cwd,
            "env": self._child_environment(cwd),
        }
        if os.name == "nt":
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        try:
            result = self._process_factory(*command, **kwargs)
        except TypeError:
            try:
                result = self._process_factory(command, **kwargs)
            except TypeError:
                result = self._process_factory(command)
        process = await result if inspect.isawaitable(result) else result
        stdin = getattr(process, "stdin", None)
        if stdin_data is not None and stdin is not None and hasattr(stdin, "write"):
            # CLIはstdinをEOFまで読んでから応答するため、先に全量を書いて閉じる。
            stdin.write(stdin_data)
            drained = stdin.drain() if hasattr(stdin, "drain") else None
            if inspect.isawaitable(drained):
                await drained
            stdin.close()
        return process

    async def _stop(self, process: Any) -> None:
        pid = getattr(process, "pid", None)
        process_group: int | None = None
        if isinstance(pid, int) and pid > 0 and os.name != "nt":
            # Capture the group while the leader is still alive.  Looking it
            # up after wait() races with reaping and can skip descendant
            # cleanup exactly when the leader exits before its children.
            with contextlib.suppress(OSError, ProcessLookupError):
                process_group = os.getpgid(pid)
        if isinstance(pid, int) and pid > 0 and os.name == "nt":
            # The npm wrapper owns a Node descendant.  Terminate the whole
            # process tree so timeout/cancellation cannot leave a child alive.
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
            # A successful wait only proves that the leader exited.  A child
            # can ignore SIGTERM and keep the process group alive, so never
            # return until the group has disappeared or has been SIGKILLed.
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

    async def _read_bounded(self, stream: Any) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = await stream.read(min(65_536, self.max_output_bytes + 1))
            if not chunk:
                break
            chunk = bytes(chunk)
            total += len(chunk)
            if total > self.max_output_bytes:
                raise ProviderUnavailable("Codex CLI response exceeded the configured size limit")
            chunks.append(chunk)
        return b"".join(chunks)

    async def _communicate(self, process: Any, cancel: asyncio.Event | None, *, timeout_seconds: float | None = None) -> tuple[bytes, bytes]:
        timeout = self.timeout_seconds if timeout_seconds is None else timeout_seconds
        stdout_stream = getattr(process, "stdout", None)
        stderr_stream = getattr(process, "stderr", None)
        if hasattr(stdout_stream, "read") and hasattr(stderr_stream, "read"):
            gather = asyncio.gather(self._read_bounded(stdout_stream), self._read_bounded(stderr_stream))
            gather_task = asyncio.ensure_future(gather)
            cancel_task: asyncio.Task[Any] | None = None
            try:
                if cancel is None:
                    return await asyncio.wait_for(gather_task, timeout=timeout)
                if cancel.is_set():
                    gather_task.cancel()
                    await asyncio.gather(gather_task, return_exceptions=True)
                    raise asyncio.CancelledError
                cancel_task = asyncio.create_task(cancel.wait())
                done, _ = await asyncio.wait({gather_task, cancel_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    gather_task.cancel()
                    await asyncio.gather(gather_task, return_exceptions=True)
                    raise asyncio.TimeoutError
                if cancel_task in done and cancel.is_set():
                    gather_task.cancel()
                    await asyncio.gather(gather_task, return_exceptions=True)
                    raise asyncio.CancelledError
                return await gather_task
            except (asyncio.CancelledError, asyncio.TimeoutError):
                gather_task.cancel()
                await asyncio.gather(gather_task, return_exceptions=True)
                raise
            finally:
                if cancel_task is not None and not cancel_task.done():
                    cancel_task.cancel()
                    await asyncio.gather(cancel_task, return_exceptions=True)
        task = asyncio.create_task(process.communicate())
        cancel_task: asyncio.Task[Any] | None = None
        try:
            if cancel is None:
                return await asyncio.wait_for(task, timeout=timeout)
            if cancel.is_set():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                raise asyncio.CancelledError
            cancel_task = asyncio.create_task(cancel.wait())
            done, _ = await asyncio.wait(
                {task, cancel_task},
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                raise asyncio.TimeoutError
            if cancel_task in done and cancel.is_set():
                raise asyncio.CancelledError
            return await task
        except (asyncio.CancelledError, asyncio.TimeoutError):
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        finally:
            if cancel_task is not None and not cancel_task.done():
                cancel_task.cancel()
                await asyncio.gather(cancel_task, return_exceptions=True)

    @staticmethod
    def _final_message(raw: bytes, *, max_output_bytes: int) -> str:
        if len(raw) > max_output_bytes:
            raise ProviderUnavailable("Codex CLI response exceeded the configured size limit")
        final: str | None = None
        for line in raw.decode("utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except (TypeError, ValueError, json.JSONDecodeError):
                # CLI diagnostics/non-JSON lines are ignored safely.
                continue
            if not isinstance(event, Mapping):
                continue
            event_type = str(event.get("type", ""))
            candidates: list[Any] = []
            if event_type in {"agent_message", "assistant_message", "message"}:
                candidates.extend([event.get("text"), event.get("content"), event.get("message")])
            item = event.get("item")
            if isinstance(item, Mapping) and str(item.get("type", "")) in {"agent_message", "assistant_message", "message"}:
                candidates.extend([item.get("text"), item.get("content"), item.get("message")])
            for candidate in candidates:
                if isinstance(candidate, str) and candidate.strip():
                    final = candidate
            # turn.completed usage is deliberately tolerated; reasoning or
            # tool events never become the final assistant response.
        if final is None:
            raise ProviderUnavailable("Codex CLI returned no final assistant message")
        return final

    async def generate(
        self,
        request: PromptRequest,
        assets: PromptAssetBundle,
        cancel: asyncio.Event | None = None,
    ) -> PromptOutput:
        capability = self.capability_for(request.model_id)
        if not request.external_egress_approved:
            raise ProviderUnavailable("Codex CLI requires external egress approval")
        if request.reasoning_effort and request.reasoning_effort not in capability.reasoning_effort:
            raise ProviderUnavailable("reasoning effort is not supported by Codex CLI")
        command = self._command(
            request.model_id,
            reasoning_effort=request.reasoning_effort or capability.default_reasoning_effort,
        )
        prompt = self._prompt(request, assets).encode("utf-8")
        temp_root = self._temp_root()
        temp_root.mkdir(parents=True, exist_ok=True)
        cwd = tempfile.mkdtemp(prefix="generation-studio-codex-", dir=temp_root)
        process: Any | None = None
        try:
            try:
                process = await self._spawn(command, cwd=cwd, stdin_data=prompt)
            except (FileNotFoundError, OSError):
                raise ProviderUnavailable("Codex CLI executable is unavailable") from None
            stdout, stderr = await self._communicate(process, cancel)
            if getattr(process, "returncode", 0) not in {0, None}:
                raise ProviderUnavailable("Codex CLI failed")
            text = self._final_message(stdout, max_output_bytes=self.max_output_bytes)
            try:
                payload = json.loads(text)
                if not isinstance(payload, Mapping):
                    raise ValueError("final message is not an object")
                if request.purpose in {"h3_base", "h3_reference"}:
                    if payload.get("kind") != request.purpose:
                        raise ValueError("H3 response kind does not match request")
                    return OpenAICompatibleProvider._typed_output(request, payload)
                return PromptOutput.model_validate(payload, strict=True)
            except (TypeError, ValueError, json.JSONDecodeError):
                raise ProviderUnavailable("Codex CLI returned an invalid typed response") from None
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError:
            raise ProviderUnavailable("Codex CLI request timed out") from None
        finally:
            # communicate() normally reaps the process.  On timeout or task
            # cancellation this is the authoritative bounded cleanup path.
            if process is not None and getattr(process, "returncode", None) is None:
                await self._stop(process)
            shutil.rmtree(cwd, ignore_errors=True)

    async def cancel(self, provider_generation_id: str) -> None:
        # Generation owns a request-scoped child; cancellation is propagated
        # through the asyncio task/event and cleanup in ``generate``.
        return None


__all__ = [
    "CODEX_ALLOWED_MODEL_IDS",
    "CODEX_EXECUTABLE_ENV",
    "CodexCLIProvider",
    "discover_codex_executable",
]
