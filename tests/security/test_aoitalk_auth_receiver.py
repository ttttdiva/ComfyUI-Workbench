"""Security boundary tests for the AoiTalk receiver."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from generation_studio.aoitalk_auth_receiver import (
    AoiTalkAuthConfig,
    AoiTalkAuthIdentityError,
    AoiTalkAuthReceiver,
    AoiTalkAuthReceiverError,
    ProviderAuthorization,
    _validate_assertion,
)

ISSUER = "https://aoitalk.example.invalid"
CALLBACK = "https://studio.example/api/v1/auth/aoitalk/callback"
AUDIENCE = "urn:aoitalk:handoff:studio"


def config(**updates):
    values = {
        "enabled": True,
        "issuer": ISSUER,
        "client_id": "studio",
        "client_secret": "secret",
        "callback_uri": CALLBACK,
        "audience": AUDIENCE,
        "identities": {(ISSUER, "user"): "prn_12345678"},
    }
    values.update(updates)
    return AoiTalkAuthConfig(**values)


def test_identity_rejects_exact_shape_violations_and_numeric_booleans():
    now = datetime(2026, 10, 17, tzinfo=UTC)
    base = {"iss": ISSUER, "sub": "user", "aud": AUDIENCE, "iat": int(now.timestamp()), "exp": int(now.timestamp()) + 30}
    for item in (
        {**base, "extra": "field"},
        {**base, "iss": True},
        {**base, "iat": True},
        {**base, "exp": "later"},
        {**base, "aud": "https://other.example"},
        {**base, "exp": now.timestamp() + 61},
        {**base, "iat": int(now.timestamp()) + 6},
    ):
        with pytest.raises(AoiTalkAuthIdentityError):
            _validate_assertion(item, config(), now)


def test_provider_url_cannot_be_an_open_redirect():
    class Provider:
        async def create_authorization_request(self, cfg, *, state, code_challenge):
            return ProviderAuthorization("https://evil.example/at/api/auth/handoff/client-authorize?request=" + "r" * 43 + "&state=" + state, 60)

    receiver = AoiTalkAuthReceiver(config(), provider=Provider())

    async def run():
        await receiver.start()

    with pytest.raises(AoiTalkAuthReceiverError):
        import asyncio
        asyncio.run(run())


def test_config_mapping_is_explicit_and_only_returns_existing_principal():
    cfg = config(identities={(ISSUER, "known"): "prn_12345678"})
    assert cfg.principal_for(ISSUER, "known") == "prn_12345678"
    assert cfg.principal_for(ISSUER, "unknown") is None
    with pytest.raises(ValueError):
        config(identities={(ISSUER, "known"): "admin"})


def test_https_origins_accept_nondefault_tls_ports_and_reject_noncanonical_forms():
    configured = config(
        issuer="https://provider.example:8443",
        callback_uri="https://studio.example:6003/api/v1/auth/aoitalk/callback",
        audience="https://studio.example:6003/audience",
        identities={("https://provider.example:8443", "known"): "prn_12345678"},
    )
    assert configured.callback_origin == "https://studio.example:6003"
    for invalid in (
        "https://provider.example:443",
        "https://*.example",
        "https://user:pass@example",
        "https://provider.example:bad",
    ):
        with pytest.raises(ValueError):
            config(issuer=invalid, identities={(invalid, "known"): "prn_12345678"})


def test_callback_uri_accepts_only_a_normalized_gateway_prefix_before_canonical_suffix():
    configured = config(callback_uri="https://studio.example/workbench/api/v1/auth/aoitalk/callback")
    assert configured.callback_uri.endswith("/workbench/api/v1/auth/aoitalk/callback")
    for invalid in (
        "https://studio.example/workbench//api/v1/auth/aoitalk/callback",
        "https://studio.example/workbench/../api/v1/auth/aoitalk/callback",
        "https://studio.example/workbench/api/v1/auth/aoitalk/callback/extra",
    ):
        with pytest.raises(ValueError):
            config(callback_uri=invalid)


def test_auth_configuration_reads_only_exact_owner_store_file_references(tmp_path):
    import json

    store = tmp_path / "AZVNetSpace" / "85_CaddyGateway" / "auth-handoff"
    store.mkdir(parents=True)
    secret = "fixture-site73-client-secret"
    secret_path = store / "client-secret-site73.txt"
    identities_path = store / "identity-map-site73.json"
    secret_path.write_text(secret + "\r\n", encoding="utf-8")
    identities_path.write_text(
        json.dumps([{"iss": ISSUER, "sub": "fixture-user", "principal_id": "prn_12345678"}]),
        encoding="utf-8",
    )
    configured = AoiTalkAuthConfig.from_env(
        {
            "LOCALAPPDATA": str(tmp_path),
            "GENERATION_STUDIO_AOITALK_AUTH_ENABLED": "true",
            "GENERATION_STUDIO_AOITALK_AUTH_ISSUER": ISSUER,
            "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID": "site73",
            "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE": str(secret_path),
            "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI": "https://aoitalk.example.invalid/site73/api/v1/auth/aoitalk/callback",
            "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE": "urn:aoitalk:handoff:site73",
            "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON_FILE": str(identities_path),
            "GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH": "/site73",
        }
    )
    assert configured.client_secret == secret
    assert configured.identities == {(ISSUER, "fixture-user"): "prn_12345678"}


def test_auth_configuration_rejects_owner_store_file_reference_outside_root(tmp_path):
    outside = tmp_path / "outside-secret.txt"
    outside.write_text("fixture-secret", encoding="utf-8")
    with pytest.raises(ValueError):
        AoiTalkAuthConfig.from_env(
            {
                "LOCALAPPDATA": str(tmp_path / "local"),
                "GENERATION_STUDIO_AOITALK_AUTH_ENABLED": "true",
                "GENERATION_STUDIO_AOITALK_AUTH_ISSUER": ISSUER,
                "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_ID": "site73",
                "GENERATION_STUDIO_AOITALK_AUTH_CLIENT_SECRET_FILE": str(outside),
                "GENERATION_STUDIO_AOITALK_AUTH_CALLBACK_URI": "https://aoitalk.example.invalid/site73/api/v1/auth/aoitalk/callback",
                "GENERATION_STUDIO_AOITALK_AUTH_AUDIENCE": "urn:aoitalk:handoff:site73",
                "GENERATION_STUDIO_AOITALK_AUTH_IDENTITIES_JSON": "{}",
                "GENERATION_STUDIO_AOITALK_AUTH_ENTRY_PATH": "/site73",
            }
        )
