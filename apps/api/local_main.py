"""Lazy entry point for the opt-in loopback local Studio process.

Importing this module does not import ``apps.api.main`` and therefore cannot
construct the public application.  The local app is created only after the
caller proves the trusted ``GENERATION_STUDIO_PROCESS_ENTRYPOINT=local``
process marker and supplies the explicit local mapping configuration.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from apps.api.local_auth import (
    LocalAuthConfigurationError,
    LocalDirectConfig,
)

_APP_CACHE: Any | None = None


def _trusted_marker(environ: Mapping[str, str]) -> bool:
    return environ.get("GENERATION_STUDIO_PROCESS_ENTRYPOINT", "").strip().lower() == "local"


def build_local_app(
    *,
    config: LocalDirectConfig | None = None,
    environ: Mapping[str, str] | None = None,
    **dependencies: Any,
) -> Any:
    """Build the local app after a trusted startup selection.

    Normal process startup must use the explicit process marker; a request
    header, Host, or client address is never consulted.
    """

    env = dict(os.environ if environ is None else environ)
    if not _trusted_marker(env):
        raise LocalAuthConfigurationError("local process marker is required")
    # A caller-supplied config is already trusted by the launcher/factory.
    # Never let a parent environment replace its service/audience binding.
    local_config = config if config is not None else LocalDirectConfig.from_env(env)
    if not local_config.enabled:
        raise LocalAuthConfigurationError("local authentication is disabled")
    if local_config.static_root is None:
        explicit_root = env.get("GENERATION_STUDIO_LOCAL_FRONTEND_ROOT")
        if explicit_root:
            local_config = LocalDirectConfig(**{**local_config.__dict__, "static_root": Path(explicit_root).resolve()})
        else:
            repo_root = Path(__file__).resolve().parents[2]
            production_dist = repo_root / "apps" / "web" / "dist"
            if production_dist.is_dir():
                local_config = LocalDirectConfig(**{**local_config.__dict__, "static_root": production_dist})
    if local_config.static_root is None or not local_config.static_root.is_dir() or not (local_config.static_root / "index.html").is_file():
        raise LocalAuthConfigurationError("local production frontend dist/index.html is unavailable")
    # Import the public factory only after the local marker and config have
    # passed.  ``main`` exposes its public app lazily, so this import carries
    # no public-app construction side effect.
    from apps.api.main import create_app

    dependencies.setdefault("database_url", env.get("GENERATION_STUDIO_DATABASE_URL"))
    dependencies.setdefault("auth_default_scope_resolver", local_config.default_scope)
    return create_app(app_entrypoint="local", local_direct_config=local_config, **dependencies)


def get_app() -> Any:
    global _APP_CACHE
    if _APP_CACHE is None:
        _APP_CACHE = build_local_app()
    return _APP_CACHE


def create_local_app(**kwargs: Any) -> Any:
    """Explicit factory alias used by launchers and focused tests."""

    return build_local_app(**kwargs)


def __getattr__(name: str) -> Any:
    if name == "app":
        return get_app()
    raise AttributeError(name)


__all__ = ["app", "build_local_app", "create_local_app", "get_app"]  # noqa: F822 - lazy module export
