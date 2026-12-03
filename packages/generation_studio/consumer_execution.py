"""Consumer-only trusted execution scope and short-lived ticket supplier.

No incoming SSO receiver is enabled by this module.  Its configuration is read
only when an authenticated consumer request actually needs a ticket.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
from typing import Any, Callable

from .aoitalk_auth_receiver import AoiTalkAuthConfig, HttpAoiTalkProviderClient, PrivateConsumerGrant
from .domain import ScopeContext


@dataclass(frozen=True)
class ConsumerExecutionContext:
    scope: ScopeContext
    revalidate: Callable[[], Any] = field(repr=False)
    retry: bool = False


_execution: ContextVar[ConsumerExecutionContext | None] = ContextVar("consumer_execution", default=None)


@contextmanager
def bind_consumer_execution(context: ConsumerExecutionContext):
    if not isinstance(context, ConsumerExecutionContext) or not isinstance(context.scope, ScopeContext) or not callable(context.revalidate):
        raise ValueError("invalid consumer execution context")
    token = _execution.set(context)
    try:
        yield
    finally:
        _execution.reset(token)


def _current() -> ConsumerExecutionContext:
    context = _execution.get()
    if context is None:
        _unavailable()
    return context


def _unavailable() -> None:
    from .llm import ProviderUnavailable
    raise ProviderUnavailable("private consumer grant unavailable")


def consumer_scope_namespace() -> str:
    scope = _current().scope
    encoded = json.dumps([scope.principal_id, scope.session_id, scope.workspace_id, scope.project_id], separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def consumer_retry() -> bool:
    return _current().retry


_ROOT_KEYS = frozenset({
    "GENERATION_STUDIO_AOITALK_AUTH_ENABLED",
    "GENERATION_STUDIO_AOITALK_AUTH_ISSUER",
    "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID",
    "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET",
    "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE",
    "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI",
    "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE",
    "GENERATION_STUDIO_AOITALK_CONSUMER_EXCHANGE_ENABLED",
    "GENERATION_STUDIO_AOITALK_CONSUMER_GATEWAY_ORIGIN",
    "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON",
    "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE",
    "GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH",
})
_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def consumer_config_from_root(env_path: Path | None = None) -> AoiTalkAuthConfig:
    """Load only the established client metadata from the fixed application root."""
    path = env_path or (Path(__file__).resolve().parents[2] / ".env")
    values: dict[str, str] = {}
    seen: set[str] = set()
    try:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = _LINE.fullmatch(line)
            if not match:
                raise ValueError("invalid root configuration")
            key, raw = match.groups()
            if key in seen:
                raise ValueError("duplicate root configuration")
            seen.add(key)
            if key not in _ROOT_KEYS:
                continue
            raw = raw.strip()
            if raw.startswith(("'", '"')):
                quoted = re.fullmatch(r'''(?:"([^"]*)"|'([^']*)')\s*(?:#.*)?''', raw)
                if not quoted:
                    raise ValueError("invalid root configuration")
                value = quoted.group(1) if quoted.group(1) is not None else quoted.group(2)
            else:
                value = re.sub(r"\s+#.*$", "", raw).strip()
            if "\x00" in value:
                raise ValueError("invalid root configuration")
            values[key] = value
        values["LOCALAPPDATA"] = os.environ.get("LOCALAPPDATA", "")
        config = AoiTalkAuthConfig.from_env(values)
        if not config.enabled or not config.consumer_exchange_enabled or not config.issuer or not config.callback_origin:
            raise ValueError("consumer configuration unavailable")
        return config
    except (OSError, ValueError):
        _unavailable()


class ConsumerHeaderSupplier:
    def __init__(self, lifecycle: Any, *, config_supplier: Callable[[], AoiTalkAuthConfig] = consumer_config_from_root,
                 provider: Any = None, clock: Callable[[], datetime] | None = None):
        self.lifecycle = lifecycle
        self.config_supplier = config_supplier
        self.provider = provider or HttpAoiTalkProviderClient()
        self.clock = clock or (lambda: datetime.now(timezone.utc))

    async def _validate(self, context: ConsumerExecutionContext) -> ScopeContext:
        result = context.revalidate()
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, ScopeContext) or any(getattr(result, key) != getattr(context.scope, key) for key in ("principal_id", "session_id", "workspace_id", "project_id")):
            _unavailable()
        return result

    async def __call__(self) -> dict[str, str]:
        context = _current()
        try:
            scope = await self._validate(context)
            config = self.config_supplier()
            if not isinstance(config, AoiTalkAuthConfig) or not config.enabled or not config.consumer_exchange_enabled or not config.issuer or not config.client_id:
                _unavailable()
            grant = await self.lifecycle.load_bound_consumer_grant(session_id=scope.session_id, principal_id=scope.principal_id, client_id=config.client_id, consumer_app="73")
            now = self.clock().timestamp()
            if (not isinstance(grant, PrivateConsumerGrant) or grant.client_id != config.client_id or grant.consumer_app != "73" or not grant.subject or type(grant.expires_at) is not int or type(grant.source_expires_at) is not int or grant.source_expires_at <= now or grant.expires_at > grant.source_expires_at or grant.expires_at > now + 60):
                _unavailable()
            if grant.expires_at <= now:
                old_grant = grant
                grant = await self.provider.renew_consumer_grant(config, grant, clock=self.clock)
                if (not isinstance(grant, PrivateConsumerGrant)
                    or grant.client_id != old_grant.client_id or grant.consumer_app != old_grant.consumer_app
                    or grant.subject != old_grant.subject or grant.source_expires_at != old_grant.source_expires_at
                    or grant.renewal_proof != old_grant.renewal_proof):
                    _unavailable()
                await self._validate(context)
                await self.lifecycle.save_private_consumer_grant(session_id=scope.session_id, principal_id=scope.principal_id, grant=grant)
            await self._validate(context)
            now = self.clock().timestamp()
            if (grant.source_expires_at <= now or not now < grant.expires_at <= min(now + 60, grant.source_expires_at)
                or not isinstance(grant.ticket, str) or not grant.ticket or len(grant.ticket) > 4096
                or any(ord(c) < 33 or ord(c) == 127 for c in grant.ticket)):
                _unavailable()
            return {"x-remote-consumer-ticket": grant.ticket}
        except Exception:
            _unavailable()


def create_consumer_providers(lifecycle: Any, *, client: Any = None,
                              config_supplier: Callable[[], AoiTalkAuthConfig] = consumer_config_from_root,
                              renewal_provider: Any = None, clock: Callable[[], datetime] | None = None,
                              base_url: str | None = None):
    """Build the normal Muse and Grok consumer providers with a shared transport.

    The HTTP client has no authentication defaults; tickets are supplied per call.
    A caller injecting a client must own its lifetime.
    """
    import httpx
    from .muse_session_provider import AoiRemoteConsumerTransport, MuseSessionProvider
    from .grok_bot_text_provider import GrokBotTextProvider

    http_client = client if client is not None else httpx.AsyncClient()
    supplier = ConsumerHeaderSupplier(lifecycle, config_supplier=config_supplier, provider=renewal_provider, clock=clock)
    resolved_base_url = base_url
    if resolved_base_url is None and (client is None or not str(client.base_url).strip() or str(client.base_url) == "/"):
        try:
            cfg = config_supplier()
            resolved_base_url = cfg.consumer_gateway_origin or (f"{cfg.issuer.rstrip('/')}/at" if cfg.issuer else None)
        except Exception:
            resolved_base_url = None
    transport = AoiRemoteConsumerTransport(http_client, base_url=resolved_base_url, get_headers=supplier)
    return (MuseSessionProvider(transport, scope_namespace=consumer_scope_namespace, retry_existing=consumer_retry),
            GrokBotTextProvider(transport, scope_namespace=consumer_scope_namespace, retry_existing=consumer_retry))
