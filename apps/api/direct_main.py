"""Lazy entry point for the credential-free direct Studio API process.

The launcher selects this module with the trusted
``GENERATION_STUDIO_PROCESS_ENTRYPOINT=direct`` marker and binds it to the
loopback port that only the direct Caddy site proxies to.  Importing the
module does not construct any application.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from apps.api.direct_entry import DIRECT_MARKER, DirectEntryConfig, DirectEntryConfigurationError

_APP_CACHE: Any | None = None


def build_direct_app(
    *,
    config: DirectEntryConfig | None = None,
    environ: Mapping[str, str] | None = None,
    **dependencies: Any,
) -> Any:
    env = dict(os.environ if environ is None else environ)
    if env.get("GENERATION_STUDIO_PROCESS_ENTRYPOINT", "").strip().lower() != DIRECT_MARKER:
        raise DirectEntryConfigurationError("direct process marker is required")
    direct_config = config if config is not None else DirectEntryConfig.from_env(env)
    from apps.api.main import create_app

    dependencies.setdefault("database_url", env.get("GENERATION_STUDIO_DATABASE_URL"))
    return create_app(app_entrypoint="direct", direct_entry_config=direct_config, **dependencies)


def get_app() -> Any:
    global _APP_CACHE
    if _APP_CACHE is None:
        _APP_CACHE = build_direct_app()
    return _APP_CACHE


def __getattr__(name: str) -> Any:
    if name == "app":
        return get_app()
    raise AttributeError(name)


__all__ = ["app", "build_direct_app", "get_app"]  # noqa: F822 - lazy module export
