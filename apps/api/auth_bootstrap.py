"""Launcher-facing wrapper for the Generation Studio auth provision CLI."""

from generation_studio.auth_bootstrap import (
    BootstrapAuthenticator,
    BootstrapConfigurationError,
    BootstrapProvisionConfig,
    ProvisionedAuthState,
    bootstrap_authenticator_from_env,
    main,
    provision_auth_state,
    provision_auth_state_from_env,
)

__all__ = [
    "BootstrapAuthenticator",
    "BootstrapConfigurationError",
    "BootstrapProvisionConfig",
    "ProvisionedAuthState",
    "bootstrap_authenticator_from_env",
    "main",
    "provision_auth_state",
    "provision_auth_state_from_env",
]


if __name__ == "__main__":  # pragma: no cover - launcher entrypoint
    raise SystemExit(main())
