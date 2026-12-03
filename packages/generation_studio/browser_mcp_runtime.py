"""Worker-owned stdio MCP runtime for browser image generation.

The browser image providers use the same public ``cua_repl`` MCP server that
is available to the local Codex desktop.  This module deliberately keeps the
boundary small:

* the executable, launch script, and environment are read from a trusted
  server-owned MCP installation;
* the child process is started with ``create_subprocess_exec`` and a narrow
  environment, never through a shell;
* only the public JSON-RPC ``tools/call`` method is exposed to providers;
* protocol and tool errors are sanitized before they cross the worker
  boundary.

It does not inspect browser cookies, storage state, page contents, or
credentials.  Browser authentication remains inside the connected desktop
browser owned by the CUA service.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

MCP_PROTOCOL_VERSION = "2025-06-18"
MCP_SERVER_NAME = "cua_repl"
MCP_REQUIRED_TOOL = "js"
MCP_RESET_TOOL = "js_reset"
MCP_MAX_MESSAGE_BYTES = 32 * 1024 * 1024
MCP_MAX_TOOLS = 256
MCP_STARTUP_TIMEOUT_SECONDS = 120.0
MCP_CALL_TIMEOUT_SECONDS = 10 * 60.0


# The launcher environment is intentionally explicit.  In particular, do
# not copy the worker's environment wholesale: it may contain database,
# auth, provider, proxy, or signing secrets.  These are the runtime settings
# used by the installed unified-computer-use MCP launcher.
_RUNTIME_ENV_ALLOWLIST = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SystemRoot",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "SYSTEMDRIVE",
        "OS",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "TEMP",
        "TMP",
        "LANG",
        "LC_ALL",
    }
)
_TRUSTED_CUA_ENV_ALLOWLIST = frozenset(
    {
        "BROWSER_USE_AVAILABLE_BACKENDS",
        "BROWSER_USE_CODEX_APP_BUILD_FLAVOR",
        "BROWSER_USE_CODEX_APP_VERSION",
        "BROWSER_USE_TINYSKY_ENABLED",
        "CODEX_CLI_PATH",
        "CODEX_HOME",
        "CUA_REPL_ENABLED_SURFACES",
        "CUA_REPL_NODE_REPL_PATH",
        "NODE_REPL_INSTRUCTIONS_USE_CASE_BROWSER",
        "NODE_REPL_INSTRUCTIONS_USE_CASE_CHROME",
        "NODE_REPL_NATIVE_PIPE_CONNECT_TIMEOUT_MS",
        "NODE_REPL_NODE_MODULE_DIRS",
        "NODE_REPL_NODE_PATH",
        "NODE_REPL_TRUSTED_CODE_PATHS",
        "NODE_REPL_TRUSTED_SERVICES",
        "SKY_CUA_NATIVE_PIPE",
        "SKY_CUA_NATIVE_PIPE_DIRECTORY",
    }
)
_SAFE_CONFIG_KEY = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,127}$")
_SAFE_REQUEST_META_ID = re.compile(r"^[A-Za-z0-9._:-]{1,160}$")
_ABSOLUTE_PATH = re.compile(r"^(?:[A-Za-z]:[\\/]|/|\\\\)")


class BrowserMcpError(RuntimeError):
    """Sanitized browser MCP transport failure."""


class BrowserMcpConfigError(BrowserMcpError):
    """The server-owned CUA MCP configuration is absent or invalid."""


class BrowserMcpProtocolError(BrowserMcpError):
    """The CUA server did not return the documented JSON-RPC shape."""


class BrowserMcpToolError(BrowserMcpError):
    """A public MCP tool rejected a call."""


def _bounded_string(value: Any, *, field_name: str, max_length: int = 8_192) -> str:
    if not isinstance(value, str) or not value or len(value) > max_length or "\x00" in value:
        raise BrowserMcpConfigError(f"browser MCP {field_name} is invalid")
    return value


def _bounded_timeout(value: Any, *, field_name: str, maximum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise BrowserMcpConfigError(f"browser MCP {field_name} is invalid")
    result = float(value)
    if not math.isfinite(result) or result < 0.001 or result > maximum:
        raise BrowserMcpConfigError(f"browser MCP {field_name} is invalid")
    return result


def _is_absolute_path(value: str) -> bool:
    # pathlib.Path.is_absolute() on Windows does not recognise a Windows
    # drive path when tests run on a POSIX host.  The config itself is shared
    # by Windows desktop and worker processes, so accept either spelling.
    return bool(_ABSOLUTE_PATH.match(value)) or Path(value).is_absolute()


@dataclass(frozen=True)
class BrowserMcpServerConfig:
    """Immutable worker-owned command description for ``cua_repl``.

    Callers in production obtain this from :func:`load_trusted_cua_config`.
    The public image request has no fields that can alter any of these values.
    Direct construction is retained for dependency injection in unit tests
    and for a launcher that has already performed equivalent validation.
    """

    command: str
    args: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)
    cwd: str | None = None
    startup_timeout_seconds: float = MCP_STARTUP_TIMEOUT_SECONDS
    call_timeout_seconds: float = MCP_CALL_TIMEOUT_SECONDS
    allowed_tools: frozenset[str] = frozenset({MCP_REQUIRED_TOOL, MCP_RESET_TOOL})
    server_name: str = MCP_SERVER_NAME

    def __post_init__(self) -> None:
        command = _bounded_string(self.command, field_name="command", max_length=4_096)
        if not _is_absolute_path(command):
            raise BrowserMcpConfigError("browser MCP command must be absolute")
        if not self.args or len(self.args) > 8:
            raise BrowserMcpConfigError("browser MCP args are invalid")
        object.__setattr__(self, "args", tuple(self.args))
        for item in self.args:
            _bounded_string(item, field_name="argument", max_length=16_384)
        # A production CUA launcher always starts through launch.mjs.  The
        # direct constructor permits a test helper script, but the trusted
        # loader below applies this check before returning a production config.
        if self.cwd is not None:
            cwd = _bounded_string(self.cwd, field_name="cwd", max_length=4_096)
            if not _is_absolute_path(cwd):
                raise BrowserMcpConfigError("browser MCP cwd must be absolute")
        if not isinstance(self.env, Mapping):
            raise BrowserMcpConfigError("browser MCP env is invalid")
        clean_env: dict[str, str] = {}
        for key, value in self.env.items():
            if not isinstance(key, str) or not _SAFE_CONFIG_KEY.fullmatch(key):
                raise BrowserMcpConfigError("browser MCP env key is invalid")
            if key not in _TRUSTED_CUA_ENV_ALLOWLIST:
                raise BrowserMcpConfigError("browser MCP env contains an unapproved key")
            clean_env[key] = _bounded_string(value, field_name="env value", max_length=16_384)
        object.__setattr__(self, "env", clean_env)
        if not isinstance(self.allowed_tools, frozenset) or MCP_REQUIRED_TOOL not in self.allowed_tools:
            raise BrowserMcpConfigError("browser MCP js tool is not enabled")
        if any(not isinstance(item, str) or not _SAFE_CONFIG_KEY.fullmatch(item) for item in self.allowed_tools):
            raise BrowserMcpConfigError("browser MCP tool allowlist is invalid")
        object.__setattr__(self, "allowed_tools", frozenset(self.allowed_tools))
        if self.server_name != MCP_SERVER_NAME:
            raise BrowserMcpConfigError("browser MCP server name is invalid")
        object.__setattr__(
            self,
            "startup_timeout_seconds",
            _bounded_timeout(self.startup_timeout_seconds, field_name="startup timeout", maximum=300.0),
        )
        object.__setattr__(
            self,
            "call_timeout_seconds",
            _bounded_timeout(self.call_timeout_seconds, field_name="call timeout", maximum=MCP_CALL_TIMEOUT_SECONDS),
        )

    @property
    def child_env(self) -> dict[str, str]:
        """Construct a secret-safe environment for the MCP child process."""

        environment = {
            key: value
            for key in _RUNTIME_ENV_ALLOWLIST
            if (value := os.environ.get(key))
        }
        environment.update(self.env)
        return environment


def _codex_home() -> Path:
    configured = os.environ.get("CODEX_HOME")
    if configured and _is_absolute_path(configured):
        return Path(configured)
    # ``Path.home`` is only used to find the already-installed Codex plugin;
    # no request-controlled path is consulted.
    return Path.home() / ".codex"


def _trusted_config_candidates() -> tuple[Path, ...]:
    root = _codex_home()
    candidates: list[Path] = []
    cache_root = root / "plugins" / "cache" / "openai-bundled" / "unified-computer-use"
    try:
        versions = sorted(
            (item for item in cache_root.iterdir() if item.is_dir()),
            key=lambda item: item.name,
            reverse=True,
        )
    except OSError:
        versions = []
    candidates.extend(item / ".mcp.json" for item in versions)
    candidates.append(
        root
        / ".tmp"
        / "bundled-marketplaces"
        / "openai-bundled"
        / "plugins"
        / "unified-computer-use"
        / ".mcp.json"
    )
    return tuple(candidates)


def _load_json_object(path: Path) -> Mapping[str, Any]:
    try:
        if not path.is_file() or path.is_symlink():
            raise BrowserMcpConfigError("trusted browser MCP config is unavailable")
        raw = path.read_text(encoding="utf-8")
        if len(raw.encode("utf-8")) > 2 * 1024 * 1024:
            raise BrowserMcpConfigError("trusted browser MCP config is too large")
        value = json.loads(raw)
    except BrowserMcpError:
        raise
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise BrowserMcpConfigError("trusted browser MCP config is unavailable") from None
    if not isinstance(value, Mapping):
        raise BrowserMcpConfigError("trusted browser MCP config is invalid")
    return value


def _server_config_from_json(path: Path, *, server_name: str) -> BrowserMcpServerConfig:
    document = _load_json_object(path)
    servers = document.get("mcpServers")
    if not isinstance(servers, Mapping):
        raise BrowserMcpConfigError("trusted browser MCP server list is invalid")
    item = servers.get(server_name)
    if not isinstance(item, Mapping):
        raise BrowserMcpConfigError("trusted browser MCP server is unavailable")
    command = _bounded_string(item.get("command"), field_name="command", max_length=4_096)
    args_value = item.get("args")
    if not isinstance(args_value, Sequence) or isinstance(args_value, (str, bytes, bytearray)):
        raise BrowserMcpConfigError("trusted browser MCP args are invalid")
    args = tuple(_bounded_string(value, field_name="argument", max_length=16_384) for value in args_value)
    if len(args) != 1 or Path(args[0]).name.lower() != "launch.mjs":
        raise BrowserMcpConfigError("trusted browser MCP launch script is invalid")
    if not _is_absolute_path(command) or not _is_absolute_path(args[0]):
        raise BrowserMcpConfigError("trusted browser MCP command is invalid")
    try:
        if not Path(command).is_file() or not Path(args[0]).is_file() or Path(command).is_symlink() or Path(args[0]).is_symlink():
            raise BrowserMcpConfigError("trusted browser MCP executable is unavailable")
    except OSError:
        raise BrowserMcpConfigError("trusted browser MCP executable is unavailable") from None

    env_value = item.get("env", {})
    if env_value is None:
        env_value = {}
    if not isinstance(env_value, Mapping):
        raise BrowserMcpConfigError("trusted browser MCP env is invalid")
    env: dict[str, str] = {}
    for key, value in env_value.items():
        # Browser plugin configs may contain only the CUA runtime settings;
        # reject unknown fields rather than silently forwarding them.
        if key not in _TRUSTED_CUA_ENV_ALLOWLIST:
            raise BrowserMcpConfigError("trusted browser MCP env contains an unapproved key")
        env[key] = _bounded_string(value, field_name="env value", max_length=16_384)
    if "CUA_REPL_NODE_REPL_PATH" not in env or not _is_absolute_path(env["CUA_REPL_NODE_REPL_PATH"]):
        raise BrowserMcpConfigError("trusted browser MCP node runtime is unavailable")
    try:
        node_repl_path = Path(env["CUA_REPL_NODE_REPL_PATH"])
        if not node_repl_path.is_file() or node_repl_path.is_symlink():
            raise BrowserMcpConfigError("trusted browser MCP node runtime is unavailable")
    except OSError:
        raise BrowserMcpConfigError("trusted browser MCP node runtime is unavailable") from None
    enabled = item.get("enabled_tools", (MCP_REQUIRED_TOOL, MCP_RESET_TOOL))
    if not isinstance(enabled, Sequence) or isinstance(enabled, (str, bytes, bytearray)):
        raise BrowserMcpConfigError("trusted browser MCP tool list is invalid")
    allowed_tools = frozenset(str(value) for value in enabled)
    if MCP_REQUIRED_TOOL not in allowed_tools:
        raise BrowserMcpConfigError("trusted browser MCP js tool is unavailable")
    startup = item.get("startup_timeout_sec", MCP_STARTUP_TIMEOUT_SECONDS)
    return BrowserMcpServerConfig(
        command=command,
        args=args,
        env=env,
        startup_timeout_seconds=_bounded_timeout(startup, field_name="startup timeout", maximum=300.0),
        allowed_tools=allowed_tools,
        server_name=server_name,
    )


def load_trusted_cua_config(
    *,
    server_name: str = MCP_SERVER_NAME,
    config_path: Path | None = None,
) -> BrowserMcpServerConfig:
    """Load the installed CUA launcher description.

    ``config_path`` is intended for trusted test/launcher dependency
    injection.  Production callers omit it; only the fixed Codex plugin
    locations are searched.  No request field is ever accepted here.
    """

    if server_name != MCP_SERVER_NAME:
        raise BrowserMcpConfigError("trusted browser MCP server name is invalid")
    candidates = (Path(config_path),) if config_path is not None else _trusted_config_candidates()
    for path in candidates:
        try:
            return _server_config_from_json(path, server_name=server_name)
        except BrowserMcpConfigError:
            continue
    raise BrowserMcpConfigError("trusted browser MCP configuration is unavailable")


@dataclass(frozen=True)
class BrowserMcpHealth:
    """Server-only health projection safe for catalog/status responses."""

    available: bool
    reason_code: str | None = None
    server_ready: bool = False
    tools_ready: bool = False

    def as_dict(self) -> dict[str, Any]:
        # Deliberately no credential/configuration bit and no command/path.
        return {
            "available": self.available,
            "reason_code": self.reason_code,
            "server_ready": self.server_ready,
            "tools_ready": self.tools_ready,
        }


ProcessFactory = Callable[..., Awaitable[asyncio.subprocess.Process]]


class McpStdioSession:
    """One worker-owned MCP JSON-RPC session.

    A session is intentionally short-lived and belongs to one browser Run.
    It is initialized and tool-discovered before any browser code runs, then
    closed after the fixed driver cleanup phase.
    """

    def __init__(
        self,
        config: BrowserMcpServerConfig,
        *,
        process_factory: ProcessFactory | None = None,
        request_meta: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config
        self._process_factory = process_factory or asyncio.create_subprocess_exec
        self._request_meta = self._validate_request_meta(request_meta)
        self._process: asyncio.subprocess.Process | None = None
        self._request_id = 0
        self._rpc_lock = asyncio.Lock()
        self._tools: frozenset[str] = frozenset()
        self._started = False

    @staticmethod
    def _validate_request_meta(value: Mapping[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        if not isinstance(value, Mapping):
            raise BrowserMcpError("browser MCP request metadata is invalid")
        allowed = {"session_id", "turn_id"}
        if set(value) != allowed:
            raise BrowserMcpError("browser MCP request metadata is invalid")
        result: dict[str, str] = {}
        for key, item in value.items():
            if not isinstance(item, str) or not _SAFE_REQUEST_META_ID.fullmatch(item):
                raise BrowserMcpError("browser MCP request metadata is invalid")
            result[key] = item
        return result

    @property
    def started(self) -> bool:
        return self._started and self._process is not None

    @property
    def tools(self) -> frozenset[str]:
        return self._tools

    async def start(self) -> None:
        if self.started:
            return
        environment = self.config.child_env
        if self._request_meta is not None:
            # node_repl's server-owned request-meta hook is the documented
            # bridge for browser-session context.  IDs are generated by the
            # worker from the durable Run and never reuse a Codex session or
            # turn credential.
            environment["NODE_REPL_REQUEST_META"] = json.dumps(
                {
                    "x-codex-turn-metadata": json.dumps(
                        self._request_meta,
                        separators=(",", ":"),
                    )
                },
                separators=(",", ":"),
            )
        kwargs: dict[str, Any] = {
            "stdin": asyncio.subprocess.PIPE,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.DEVNULL,
            "env": environment,
            # The fixed driver returns a bounded base64 image/result in one
            # JSON-RPC line.  Match the protocol cap instead of asyncio's
            # default 64 KiB StreamReader limit.
            "limit": MCP_MAX_MESSAGE_BYTES + 1024,
        }
        if self.config.cwd is not None:
            kwargs["cwd"] = self.config.cwd
        try:
            process = await self._process_factory(self.config.command, *self.config.args, **kwargs)
        except (OSError, ValueError, TypeError):
            raise BrowserMcpError("browser MCP process is unavailable") from None
        self._process = process
        try:
            initialize = await self._request(
                "initialize",
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {
                        "name": "generation-studio-browser-image",
                        "version": "0.1.0",
                    },
                },
                timeout=self.config.startup_timeout_seconds,
            )
            if not isinstance(initialize, Mapping):
                raise BrowserMcpProtocolError("browser MCP initialize response is invalid")
            await self._notify("notifications/initialized")
            tools_result = await self._request(
                "tools/list",
                {},
                timeout=self.config.startup_timeout_seconds,
            )
            self._tools = self._parse_tools(tools_result)
            if MCP_REQUIRED_TOOL not in self._tools:
                raise BrowserMcpProtocolError("browser MCP js tool is unavailable")
            self._started = True
        except asyncio.CancelledError:
            await self.close()
            raise
        except BrowserMcpError:
            await self.close()
            raise
        except (TimeoutError, OSError, UnicodeError, ValueError, TypeError):
            await self.close()
            raise BrowserMcpError("browser MCP startup failed") from None

    @staticmethod
    def _parse_tools(value: Any) -> frozenset[str]:
        if not isinstance(value, Mapping):
            raise BrowserMcpProtocolError("browser MCP tools response is invalid")
        tools = value.get("tools")
        if not isinstance(tools, Sequence) or isinstance(tools, (str, bytes, bytearray)) or len(tools) > MCP_MAX_TOOLS:
            raise BrowserMcpProtocolError("browser MCP tools response is invalid")
        names: set[str] = set()
        for item in tools:
            if not isinstance(item, Mapping) or not isinstance(item.get("name"), str):
                raise BrowserMcpProtocolError("browser MCP tools response is invalid")
            name = item["name"]
            if _SAFE_CONFIG_KEY.fullmatch(name):
                names.add(name)
        return frozenset(names)

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Any:
        if not self.started:
            raise BrowserMcpError("browser MCP session is not started")
        if name not in self.config.allowed_tools or name not in self._tools:
            raise BrowserMcpToolError("browser MCP tool is unavailable")
        if not isinstance(arguments, Mapping):
            raise BrowserMcpToolError("browser MCP tool arguments are invalid")
        # The only public execution schema used by this provider is js:{code}.
        # Keep a strict shape at this boundary so no hidden tool or arbitrary
        # transport method can be smuggled through a browser request.
        if name == MCP_REQUIRED_TOOL and set(arguments) != {"code"}:
            raise BrowserMcpToolError("browser MCP js arguments are invalid")
        if name == MCP_REQUIRED_TOOL and (
            not isinstance(arguments.get("code"), str)
            or not arguments["code"]
            or len(arguments["code"].encode("utf-8")) > MCP_MAX_MESSAGE_BYTES
        ):
            raise BrowserMcpToolError("browser MCP js code is invalid")
        return await self._request(
            "tools/call",
            {"name": name, "arguments": dict(arguments)},
            timeout=self.config.call_timeout_seconds,
        )

    async def _notify(self, method: str) -> None:
        process = self._process
        if process is None or process.stdin is None:
            raise BrowserMcpError("browser MCP process is unavailable")
        payload = (json.dumps({"jsonrpc": "2.0", "method": method}, separators=(",", ":")) + "\n").encode("utf-8")
        try:
            process.stdin.write(payload)
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionError, OSError):
            raise BrowserMcpError("browser MCP transport failed") from None

    async def _request(self, method: str, params: Mapping[str, Any], *, timeout: float) -> Any:
        async with self._rpc_lock:
            process = self._process
            if process is None or process.stdin is None or process.stdout is None:
                raise BrowserMcpError("browser MCP process is unavailable")
            self._request_id += 1
            request_id = self._request_id
            wire_params = dict(params)
            request_meta: dict[str, str] | None = None
            if self._request_meta is not None:
                # Keep the public MCP metadata shape alongside the node_repl
                # process hook.  The installed server consumes
                # ``request_meta``; MCP-aware hosts may instead forward the
                # same turn context from ``_meta``.
                request_meta = {
                    "x-codex-turn-metadata": json.dumps(
                        self._request_meta,
                        separators=(",", ":"),
                    )
                }
                if method == "tools/call":
                    wire_params.setdefault("_meta", request_meta)
            payload = (
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "method": method,
                        "params": wire_params,
                        **({"request_meta": request_meta} if request_meta is not None else {}),
                    },
                    separators=(",", ":"),
                    ensure_ascii=False,
                )
                + "\n"
            ).encode("utf-8")
            if len(payload) > MCP_MAX_MESSAGE_BYTES:
                raise BrowserMcpProtocolError("browser MCP request is too large")
            try:
                process.stdin.write(payload)
                await process.stdin.drain()
                while True:
                    message = await asyncio.wait_for(self._read_message(process.stdout), timeout=timeout)
                    if not isinstance(message, Mapping):
                        raise BrowserMcpProtocolError("browser MCP response is invalid")
                    # Notifications and unrelated server requests can appear
                    # between responses.  They carry no result for this id.
                    if message.get("id") != request_id:
                        continue
                    if "error" in message:
                        raise BrowserMcpToolError("browser MCP request failed")
                    if "result" not in message:
                        raise BrowserMcpProtocolError("browser MCP response is invalid")
                    return message["result"]
            except asyncio.CancelledError:
                raise
            except TimeoutError:
                raise BrowserMcpError("browser MCP request timed out") from None
            except (BrokenPipeError, ConnectionError, OSError, UnicodeError, ValueError, json.JSONDecodeError):
                raise BrowserMcpError("browser MCP transport failed") from None

    @staticmethod
    async def _read_message(reader: asyncio.StreamReader) -> Any:
        while True:
            first = await reader.readline()
            if not first:
                raise BrowserMcpError("browser MCP process closed")
            if len(first) > MCP_MAX_MESSAGE_BYTES:
                raise BrowserMcpProtocolError("browser MCP response is too large")
            stripped = first.strip()
            # Support the legacy Content-Length framing as well as the
            # newline framing emitted by the installed MCP launcher.
            if stripped.lower().startswith(b"content-length:"):
                try:
                    length = int(stripped.split(b":", 1)[1].strip())
                except (ValueError, IndexError):
                    raise BrowserMcpProtocolError("browser MCP framing is invalid") from None
                if length < 1 or length > MCP_MAX_MESSAGE_BYTES:
                    raise BrowserMcpProtocolError("browser MCP response is too large")
                separator = await reader.readline()
                if separator.strip():
                    raise BrowserMcpProtocolError("browser MCP framing is invalid")
                body = await reader.readexactly(length)
                return json.loads(body.decode("utf-8"))
            # A child may print a harmless startup line to stdout. Ignore only
            # non-JSON lines; never surface them to logs or callers.
            try:
                return json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

    async def close(self) -> None:
        process = self._process
        self._started = False
        self._tools = frozenset()
        self._process = None
        if process is None:
            return
        try:
            if process.stdin is not None:
                process.stdin.close()
                wait_closed = getattr(process.stdin, "wait_closed", None)
                if callable(wait_closed):
                    await wait_closed()
        except (BrokenPipeError, ConnectionError, OSError):
            pass
        try:
            if process.returncode is None:
                process.terminate()
            await asyncio.wait_for(process.wait(), timeout=2.0)
        except (TimeoutError, ProcessLookupError, OSError, ValueError):
            try:
                if process.returncode is None:
                    process.kill()
                await asyncio.wait_for(process.wait(), timeout=2.0)
            except (TimeoutError, ProcessLookupError, OSError, ValueError, RuntimeError, asyncio.CancelledError):
                return

    async def __aenter__(self) -> "McpStdioSession":  # noqa: PYI034, UP037 - Python 3.10 runtime compatibility
        await self.start()
        return self

    async def __aexit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None) -> None:
        await self.close()


McpStdioClient = McpStdioSession
BrowserMcpRuntime = McpStdioSession
BrowserMcpConfig = BrowserMcpServerConfig


async def probe_cua_health(
    config: BrowserMcpServerConfig | None = None,
    *,
    process_factory: ProcessFactory | None = None,
) -> BrowserMcpHealth:
    """Perform a real initialize/tools-list probe with sanitized output."""

    try:
        selected = config or load_trusted_cua_config()
        async with McpStdioSession(selected, process_factory=process_factory):
            return BrowserMcpHealth(available=True, server_ready=True, tools_ready=True)
    except BrowserMcpConfigError:
        return BrowserMcpHealth(available=False, reason_code="browser_connection_required")
    except (BrowserMcpError, OSError, ValueError, TypeError):
        return BrowserMcpHealth(available=False, reason_code="browser_unavailable")


__all__ = [
    "MCP_MAX_MESSAGE_BYTES",
    "MCP_PROTOCOL_VERSION",
    "MCP_REQUIRED_TOOL",
    "MCP_RESET_TOOL",
    "MCP_SERVER_NAME",
    "BrowserMcpConfig",
    "BrowserMcpConfigError",
    "BrowserMcpError",
    "BrowserMcpHealth",
    "BrowserMcpProtocolError",
    "BrowserMcpRuntime",
    "BrowserMcpServerConfig",
    "BrowserMcpToolError",
    "McpStdioClient",
    "McpStdioSession",
    "load_trusted_cua_config",
    "probe_cua_health",
]
