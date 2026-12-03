"""Focused synthetic checks for the isolated local cookie listener."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from apps.api.local_auth import LocalAuthConfigurationError, LocalDirectConfig, LOCAL_ACCESS_COOKIE_NAME
from apps.api.local_main import build_local_app
from apps.api.main import create_app
from generation_studio.auth_lifecycle import InMemoryAuthLifecycle, ScopeMembership
from generation_studio.comfy import HttpComfyAdapter
from generation_studio.domain import MembershipRole
from generation_studio.security import AuthenticationError, TokenService


PRINCIPAL = "prn_local_cookie01"
WORKSPACE = "wsp_local_cookie01"
PROJECT = "prj_local_cookie01"
ALT_PRINCIPAL = "prn_alt_cookie01"
ALT_WORKSPACE = "wsp_alt_cookie01"
ALT_PROJECT = "prj_alt_cookie01"
ORIGIN = "https://127.0.0.1:18073"
NAV_HEADERS = {"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"}


class CanonicalReceiptLifecycle(InMemoryAuthLifecycle):
    def revoke_with_receipt(self, **kwargs):
        receipt = super().revoke_with_receipt(**kwargs)
        return {key: receipt[key] for key in ("receipt_id", "action", "session_id", "family_id", "revoked", "revoked_at", "generation")}


class AuthenticateFailureLifecycle(CanonicalReceiptLifecycle):
    def authenticate_access(self, _access_token, **_kwargs):
        raise AuthenticationError("synthetic post-issue failure")


def _config(**overrides) -> LocalDirectConfig:
    values = {
        "enabled": True,
        "principal_id": PRINCIPAL,
        "workspace_id": WORKSPACE,
        "project_id": PROJECT,
    }
    values.update(overrides)
    return LocalDirectConfig(**values)


def _lifecycle() -> CanonicalReceiptLifecycle:
    membership = ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4)
    return CanonicalReceiptLifecycle(
        TokenService(
            pepper="local-cookie-synthetic",
            access_ttl=timedelta(minutes=15),
            refresh_ttl=timedelta(days=1),
        ),
        membership_resolver=lambda *_args: membership,
        default_scope_resolver=lambda _principal: membership,
    )


def _multi_scope_lifecycle() -> tuple[CanonicalReceiptLifecycle, object]:
    memberships = {
        (PRINCIPAL, WORKSPACE, PROJECT): ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4),
        (ALT_PRINCIPAL, ALT_WORKSPACE, ALT_PROJECT): ScopeMembership(ALT_PRINCIPAL, ALT_WORKSPACE, ALT_PROJECT, MembershipRole.VIEWER, policy_version=1),
    }
    lifecycle = CanonicalReceiptLifecycle(
        TokenService(
            pepper="local-cookie-multi-synthetic",
            access_ttl=timedelta(minutes=15),
            refresh_ttl=timedelta(days=1),
        ),
        membership_resolver=lambda principal, workspace, project: memberships.get((principal, workspace, project)),
        default_scope_resolver=lambda _principal: memberships[(PRINCIPAL, WORKSPACE, PROJECT)],
    )
    return lifecycle, lifecycle.issue(ALT_PRINCIPAL, ALT_WORKSPACE, ALT_PROJECT)


def _client(lifecycle=None, *, config=None) -> TestClient:
    return TestClient(
        create_app(
            app_entrypoint="local",
            local_direct_config=config or _config(),
            auth_lifecycle=lifecycle or _lifecycle(),
            database_url="",
        ),
        base_url=ORIGIN,
        client=("127.0.0.1", 50_000),
    )


def _complete(client: TestClient) -> None:
    entry = client.get(
        "/api/v1/auth/local/entry",
        headers=NAV_HEADERS,
    )
    assert entry.status_code == 200
    nonce = re.search(r'name="studio-auth-nonce" content="([^"]+)"', entry.text).group(1)
    response = client.post(
        "/api/v1/auth/local/complete",
        headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"},
        json={"nonce": nonce},
    )
    assert response.status_code == 200
    assert response.json()["transport"] == "cookie"
    assert LOCAL_ACCESS_COOKIE_NAME in response.headers["set-cookie"]


def test_local_factory_is_default_off_and_requires_all_explicit_mapping_ids() -> None:
    assert LocalDirectConfig.from_env({}).enabled is False
    assert LocalDirectConfig.from_env({"GENERATION_STUDIO_LOCAL_DIRECT_ENABLED": "false"}).enabled is False
    assert LocalDirectConfig.from_env({"GENERATION_STUDIO_LOCAL_AUTH_ENABLED": "true"}).enabled is False
    try:
        LocalDirectConfig.from_env({"GENERATION_STUDIO_LOCAL_DIRECT_ENABLED": "true"})
    except ValueError:
        pass
    else:
        raise AssertionError("partial local mapping must fail closed")


def test_local_factory_reads_optional_auth_binding_and_rejects_ambiguous_values() -> None:
    base = {
        "GENERATION_STUDIO_LOCAL_DIRECT_ENABLED": "true",
        "GENERATION_STUDIO_LOCAL_PRINCIPAL_ID": PRINCIPAL,
        "GENERATION_STUDIO_LOCAL_WORKSPACE_ID": WORKSPACE,
        "GENERATION_STUDIO_LOCAL_PROJECT_ID": PROJECT,
        "GENERATION_STUDIO_LOCAL_AUTH_SERVICE": "receiver73",
        "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "urn:aoi:local",
    }
    config = LocalDirectConfig.from_env(base)
    assert config.service == "receiver73"
    assert config.audience == "urn:aoi:local"

    partial_service = {key: value for key, value in base.items() if key != "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE"}
    partial_audience = {key: value for key, value in base.items() if key != "GENERATION_STUDIO_LOCAL_AUTH_SERVICE"}
    invalid = (
        partial_service,
        partial_audience,
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_SERVICE": ""},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "   "},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_SERVICE": "receiver\n73"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "urn:aoi:\x00local"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "urn:aoi:\x7flocal"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://example.com?scope=local"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://EXAMPLE.com"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://example.com/%2F"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://example.com/a/../b"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://user@example.com"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "https://example.com:443"},
        {**base, "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "local audience"},
    )
    for override in invalid:
        try:
            LocalDirectConfig.from_env(override)
        except LocalAuthConfigurationError:
            pass
        else:
            raise AssertionError(f"invalid local auth binding was accepted: {override!r}")


def test_local_factory_from_env_none_reads_the_process_contract(monkeypatch) -> None:
    values = {
        "GENERATION_STUDIO_LOCAL_DIRECT_ENABLED": "true",
        "GENERATION_STUDIO_LOCAL_PRINCIPAL_ID": PRINCIPAL,
        "GENERATION_STUDIO_LOCAL_WORKSPACE_ID": WORKSPACE,
        "GENERATION_STUDIO_LOCAL_PROJECT_ID": PROJECT,
        "GENERATION_STUDIO_LOCAL_AUTH_SERVICE": "receiver73",
        "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "urn:aoi:process",
    }
    for key, value in values.items():
        monkeypatch.setenv(key, value)
    config = LocalDirectConfig.from_env()
    assert config.service == "receiver73"
    assert config.audience == "urn:aoi:process"


def test_local_entry_completion_current_and_self_logout_use_distinct_cookie() -> None:
    lifecycle = _lifecycle()
    with _client(lifecycle) as client:
        assert client.get("/", headers=NAV_HEADERS, follow_redirects=False).status_code == 303
        fresh_entry = client.get("/api/v1/auth/local/entry", headers=NAV_HEADERS)
        assert "studio.cookie.logout-intent" in fresh_entry.text
        assert "認証を再開" in fresh_entry.text
        assert "sessionStorage" in fresh_entry.text
        _complete(client)
        current = client.get("/api/v1/auth/local/current")
        assert current.status_code == 200
        assert current.json()["session"]["role"] == "editor"
        assert client.get("/api/v1/auth/local/session-check").status_code == 503
        session = client.get("/api/v1/session")
        assert session.status_code == 200
        assert session.json()["scope"] == {"workspace_id": WORKSPACE, "project_id": PROJECT}
        assert client.head("/api/v1/session").status_code == 200
        assert client.post("/api/v1/session/project", json={"project_id": PROJECT}).status_code == 403
        assert client.get("/api/v1/auth/session").status_code == 404
        logout = client.post(
            "/api/v1/auth/local/logout",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"},
            json={},
        )
        assert logout.status_code == 200
        assert logout.json() == {"schema_version": "1.0", "transport": "cookie", "revoked": True}
        assert client.get("/api/v1/auth/local/current").status_code == 401


def test_local_session_check_requires_configured_service_scope() -> None:
    config = LocalDirectConfig.from_env(
        {
            "GENERATION_STUDIO_LOCAL_DIRECT_ENABLED": "true",
            "GENERATION_STUDIO_LOCAL_PRINCIPAL_ID": PRINCIPAL,
            "GENERATION_STUDIO_LOCAL_WORKSPACE_ID": WORKSPACE,
            "GENERATION_STUDIO_LOCAL_PROJECT_ID": PROJECT,
            "GENERATION_STUDIO_LOCAL_AUTH_SERVICE": "studio-local",
            "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "urn:test:local",
        }
    )
    with _client(config=config) as client:
        _complete(client)
        response = client.get(
            "/api/v1/auth/local/session-check",
            headers={"X-AZV-Auth-Service": "studio-local", "X-AZV-Auth-Audience": "urn:test:local"},
        )
        assert response.status_code == 200
        assert response.headers["X-AZV-Auth-Service"] == "studio-local"
        assert response.headers["X-AZV-Auth-Audience"] == "urn:test:local"
        assert response.headers["X-AZV-Auth-Subject"] == PRINCIPAL
        assert client.get(
            "/api/v1/auth/local/session-check",
            headers={"X-AZV-Auth-Service": "receiver85", "X-AZV-Auth-Audience": "urn:test:local"},
        ).status_code == 403
        assert client.get(
            "/api/v1/auth/local/session-check",
            headers={"X-AZV-Auth-Service": "studio-local", "X-AZV-Auth-Audience": "urn:wrong"},
        ).status_code == 403


def test_manual_local_entry_reuses_valid_cookie_without_extending_it() -> None:
    with _client() as client:
        _complete(client)
        before = client.cookies.get(LOCAL_ACCESS_COOKIE_NAME)
        response = client.get("/api/v1/auth/local/entry", headers=NAV_HEADERS, follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/"
        assert LOCAL_ACCESS_COOKIE_NAME not in response.headers.get("set-cookie", "")
        assert client.cookies.get(LOCAL_ACCESS_COOKIE_NAME) == before


def test_manual_local_entry_clears_invalid_cookie_and_starts_one_bounded_flow() -> None:
    with _client() as client:
        response = client.get(
            "/api/v1/auth/local/entry",
            headers={**NAV_HEADERS, "Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}=sta_unknownentry01"},
            follow_redirects=False,
        )
        assert response.status_code == 200
        assert LOCAL_ACCESS_COOKIE_NAME in response.headers.get("set-cookie", "")
        assert "access_token" not in response.text
        _complete(client)


def test_manual_local_entry_rejects_foreign_and_mixed_cookie_inputs() -> None:
    lifecycle = _lifecycle()
    credentials = lifecycle.issue(PRINCIPAL, WORKSPACE, PROJECT)
    with _client(lifecycle) as client:
        foreign = client.get(
            "/api/v1/auth/local/entry",
            headers={**NAV_HEADERS, "Cookie": "__Host-studio_access=sta_foreignentry01"},
            follow_redirects=False,
        )
        assert foreign.status_code == 400
        mixed = client.get(
            "/api/v1/auth/local/entry",
            headers={
                **NAV_HEADERS,
                "Authorization": f"Bearer {credentials.access_token}",
                "Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}={credentials.access_token}",
            },
            follow_redirects=False,
        )
        assert mixed.status_code == 400


def test_authenticated_root_preserves_query_and_expired_cookie_returns_to_entry(tmp_path) -> None:
    (tmp_path / "index.html").write_text("<html><head></head><body>local</body></html>", encoding="utf-8")
    now = [datetime.now(UTC)]
    membership = ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4)
    lifecycle = CanonicalReceiptLifecycle(
        TokenService(
            pepper="local-cookie-root-synthetic",
            access_ttl=timedelta(seconds=60),
            refresh_ttl=timedelta(days=1),
        ),
        clock=lambda: now[0],
        membership_resolver=lambda *_args: membership,
        default_scope_resolver=lambda _principal: membership,
    )
    config = _config(static_root=tmp_path)
    with _client(lifecycle, config=config) as client:
        invalid = client.get(
            "/",
            headers={**NAV_HEADERS, "Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}=sta_unknowncookie01"},
            follow_redirects=False,
        )
        assert invalid.status_code == 303
        assert invalid.headers["location"] == "/api/v1/auth/local/entry"
        assert LOCAL_ACCESS_COOKIE_NAME in invalid.headers.get("set-cookie", "")
        _complete(client)
        query_root = client.get("/?studio=create&surface=image-generate", headers=NAV_HEADERS)
        assert query_root.status_code == 200
        assert 'name="studio-auth-entrypoint" content="local"' in query_root.text
        assert client.head("/?studio=create&surface=image-generate", headers=NAV_HEADERS).status_code == 200
        now[0] += timedelta(minutes=2)
        expired = client.get("/", headers=NAV_HEADERS, follow_redirects=False)
        assert expired.status_code == 303
        assert expired.headers["location"] == "/api/v1/auth/local/entry"
        assert LOCAL_ACCESS_COOKIE_NAME in expired.headers.get("set-cookie", "")
        _complete(client)


def test_root_foreign_mixed_cookie_and_database_failure_do_not_reissue() -> None:
    with _client() as client:
        foreign = client.get(
            "/",
            headers={**NAV_HEADERS, "Cookie": "__Host-studio_access=sta_foreigncookie01"},
            follow_redirects=False,
        )
        assert foreign.status_code == 401
        assert "location" not in foreign.headers
        wrong_origin = client.get(
            "/",
            headers={**NAV_HEADERS, "Origin": "https://evil.example"},
            follow_redirects=False,
        )
        assert wrong_origin.status_code == 403
        assert "location" not in wrong_origin.headers

    lifecycle = _lifecycle()
    credentials = lifecycle.issue(PRINCIPAL, WORKSPACE, PROJECT)
    with _client(lifecycle) as client:
        mixed = client.get(
            "/",
            headers={
                **NAV_HEADERS,
                "Authorization": f"Bearer {credentials.access_token}",
                "Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}={credentials.access_token}",
            },
            follow_redirects=False,
        )
        assert mixed.status_code == 401
        assert "location" not in mixed.headers

    class DatabaseFailureLifecycle(CanonicalReceiptLifecycle):
        def authenticate_access(self, _access_token, **_kwargs):
            raise RuntimeError("synthetic database failure")

    failing = DatabaseFailureLifecycle(
        TokenService(pepper="local-cookie-db-failure", access_ttl=timedelta(minutes=15), refresh_ttl=timedelta(days=1)),
        membership_resolver=lambda *_args: ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4),
        default_scope_resolver=lambda _principal: {"principal_id": PRINCIPAL, "workspace_id": WORKSPACE, "project_id": PROJECT},
    )
    credentials = failing.issue(PRINCIPAL, WORKSPACE, PROJECT)
    with _client(failing) as client:
        failed = client.get(
            "/",
            headers={**NAV_HEADERS, "Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}={credentials.access_token}"},
            follow_redirects=False,
        )
        assert failed.status_code == 503
        assert "location" not in failed.headers


def test_local_rejects_public_cookie_mixed_transport_and_forwarded_headers() -> None:
    with _client() as client:
        cross_site_entry = client.get(
            "/api/v1/auth/local/entry",
            headers={"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Mode": "navigate", "Sec-Fetch-Dest": "document"},
        )
        assert cross_site_entry.status_code == 403
        assert "set-cookie" not in {key.lower() for key in cross_site_entry.headers}
        assert client.get(
            "/api/v1/auth/local/current",
            headers={"Cookie": "__Host-studio_access=sta_foreigncookie01"},
        ).status_code == 401
        assert client.get(
            "/api/v1/auth/local/current",
            headers={"Authorization": "Bearer sta_foreigncookie01"},
        ).status_code == 401
        assert client.get(
            "/api/v1/auth/local/entry",
            headers={"X-Forwarded-Proto": "https"},
        ).status_code == 404
        assert client.post(
            "/api/v1/auth/local/complete",
            headers={"Origin": "https://127.0.0.1:18074", "Sec-Fetch-Site": "same-origin"},
            json={},
        ).status_code == 403


def test_local_scope_and_nonce_inputs_are_typed_and_server_bound() -> None:
    with _client() as client:
        entry = client.get(
            "/api/v1/auth/local/entry",
            headers=NAV_HEADERS,
        )
        nonce = re.search(r'name="studio-auth-nonce" content="([^"]+)"', entry.text).group(1)
        invalid_nonce = client.post(
            "/api/v1/auth/local/complete",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"},
            json={"nonce": 1},
        )
        assert invalid_nonce.status_code == 400
        assert client.get("/api/v1/auth/local/current", headers={"X-Principal": PRINCIPAL}).status_code == 401
        assert nonce
    for protected_path in ("//evil", "/studio", "/api/v1/auth/local/entry"):
        try:
            _config(protected_path=protected_path)
        except ValueError:
            pass
        else:
            raise AssertionError("local protected path must remain the fixed root")


def test_public_bearer_does_not_accept_or_mix_local_cookie() -> None:
    from apps.api.main import create_app as create_public_app

    lifecycle = _lifecycle()
    credentials = lifecycle.issue(PRINCIPAL, WORKSPACE, PROJECT)
    with TestClient(create_public_app(auth_lifecycle=lifecycle, database_url=""), base_url="https://127.0.0.1:8000") as client:
        local_cookie = {"Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}={credentials.access_token}"}
        foreign_only = client.get("/api/v1/auth/session", headers=local_cookie)
        assert foreign_only.status_code == 401
        mixed = client.get(
            "/api/v1/auth/session",
            headers={"Authorization": f"Bearer {credentials.access_token}", **local_cookie},
        )
        assert mixed.status_code in {400, 401}
        assert "set-cookie" not in {key.lower() for key in mixed.headers}


def test_local_rejects_a_valid_token_from_another_scope() -> None:
    lifecycle, alternate = _multi_scope_lifecycle()
    with _client(lifecycle) as client:
        response = client.get(
            "/api/v1/auth/local/current",
            headers={"Cookie": f"{LOCAL_ACCESS_COOKIE_NAME}={alternate.access_token}"},
        )
        assert response.status_code == 401
        assert LOCAL_ACCESS_COOKIE_NAME not in response.headers.get("set-cookie", "")


def test_local_completion_cleans_up_a_family_when_post_issue_auth_fails() -> None:
    lifecycle = AuthenticateFailureLifecycle(
        TokenService(
            pepper="local-cookie-cleanup-synthetic",
            access_ttl=timedelta(minutes=15),
            refresh_ttl=timedelta(days=1),
        ),
        membership_resolver=lambda *_args: ScopeMembership(PRINCIPAL, WORKSPACE, PROJECT, MembershipRole.EDITOR, policy_version=4),
        default_scope_resolver=lambda _principal: {"principal_id": PRINCIPAL, "workspace_id": WORKSPACE, "project_id": PROJECT},
    )
    with _client(lifecycle) as client:
        entry = client.get(
            "/api/v1/auth/local/entry",
            headers=NAV_HEADERS,
        )
        nonce = re.search(r'name="studio-auth-nonce" content="([^"]+)"', entry.text).group(1)
        response = client.post(
            "/api/v1/auth/local/complete",
            headers={"Origin": ORIGIN, "Sec-Fetch-Site": "same-origin"},
            json={"nonce": nonce},
        )
        assert response.status_code == 503
        assert "access_token" not in response.text
        assert LOCAL_ACCESS_COOKIE_NAME not in response.headers.get("set-cookie", "")


def test_local_main_requires_a_production_index(tmp_path) -> None:
    env = {"GENERATION_STUDIO_PROCESS_ENTRYPOINT": "local"}
    missing = _config(static_root=tmp_path / "missing")
    try:
        build_local_app(config=missing, environ=env, database_url="")
    except LocalAuthConfigurationError:
        pass
    else:
        raise AssertionError("local_main must fail closed when index.html is unavailable")


def test_local_main_does_not_use_ambient_environment_for_an_empty_mapping(tmp_path, monkeypatch) -> None:
    (tmp_path / "index.html").write_text("<html><head></head><body>local</body></html>", encoding="utf-8")
    monkeypatch.setenv("GENERATION_STUDIO_PROCESS_ENTRYPOINT", "local")
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_DIRECT_ENABLED", "true")
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_FRONTEND_ROOT", str(tmp_path))
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_PRINCIPAL_ID", PRINCIPAL)
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_WORKSPACE_ID", WORKSPACE)
    monkeypatch.setenv("GENERATION_STUDIO_LOCAL_PROJECT_ID", PROJECT)
    try:
        build_local_app(environ={})
    except LocalAuthConfigurationError as exc:
        assert "process marker" in str(exc)
    else:
        raise AssertionError("empty local environment must not inherit the ambient process marker")


def test_local_main_keeps_explicit_config_ahead_of_environment_binding(tmp_path) -> None:
    (tmp_path / "index.html").write_text("<html><head></head><body>local</body></html>", encoding="utf-8")
    trusted = _config(static_root=tmp_path, service="receiver73", audience="urn:aoi:trusted")
    app = build_local_app(
        config=trusted,
        environ={
            "GENERATION_STUDIO_PROCESS_ENTRYPOINT": "local",
            "GENERATION_STUDIO_LOCAL_AUTH_SERVICE": "receiver85",
            "GENERATION_STUDIO_LOCAL_AUTH_AUDIENCE": "urn:aoi:poison",
        },
        auth_lifecycle=_lifecycle(),
        database_url="",
    )
    assert app.state.local_auth.service == "receiver73"
    assert app.state.local_auth.audience == "urn:aoi:trusted"


def test_local_main_selects_http_comfy_adapter_from_explicit_runtime_environment(tmp_path, monkeypatch) -> None:
    (tmp_path / "index.html").write_text("<html><head></head><body>local</body></html>", encoding="utf-8")
    comfy_root = tmp_path / "portable-comfy"
    cas_root = tmp_path / "cas"
    comfy_root.mkdir()
    cas_root.mkdir()
    env = {
        "GENERATION_STUDIO_PROCESS_ENTRYPOINT": "local",
        "GENERATION_STUDIO_COMFY_URL": "http://192.0.2.10:18188",
        "GENERATION_STUDIO_COMFY_ALLOWED_HOSTS": "192.0.2.10,localhost",
        "GENERATION_STUDIO_COMFY_ROOT": str(comfy_root),
        "GENERATION_STUDIO_CAS_ROOT": str(cas_root),
        "GENERATION_STUDIO_IMAGE_PROVIDER_ID": "synthetic-local",
        "GENERATION_STUDIO_IMAGE_MODEL_ID": "synthetic-qwen",
    }
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    app = build_local_app(
        config=_config(static_root=tmp_path),
        environ=env,
        auth_lifecycle=_lifecycle(),
        database_url="",
    )

    assert isinstance(app.state.studio.adapter, HttpComfyAdapter)
    assert app.state.studio.adapter.base_url == "http://192.0.2.10:18188"
