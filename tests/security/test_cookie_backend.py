"""Negative transport checks for the optional AoiTalk access cookie."""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.auth_contract.test_cookie_backend import ORIGIN, _app, _complete


def _access_value(client: TestClient) -> str:
    return str(client.cookies.get("__Host-studio_access", domain=ORIGIN.removeprefix("https://")))


def test_duplicate_cookie_header_and_malformed_cookie_do_not_clear_valid_access() -> None:
    with TestClient(_app(), base_url=ORIGIN) as client:
        _complete(client)
        assert client.get("/api/v1/auth/aoitalk/start").status_code == 400
        access = _access_value(client)
        duplicate = client.get(
            "/api/v1/auth/aoitalk/current",
            headers=[
                ("Cookie", f"__Host-studio_access={access}"),
                ("Cookie", f"__Host-studio_access={access}"),
            ],
        )
        assert duplicate.status_code == 401
        assert "set-cookie" not in duplicate.headers
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 200
        malformed = client.get(
            "/api/v1/auth/aoitalk/current",
            headers={"Cookie": "__Host-studio_access"},
        )
        assert malformed.status_code == 401
        assert "set-cookie" not in malformed.headers
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 200


def test_invalid_access_cookie_is_cleared_only_after_lifecycle_rejection() -> None:
    with TestClient(_app(), base_url=ORIGIN) as client:
        _complete(client)
        client.cookies.set("__Host-studio_access", "sta_invalidcookie", domain="studio.example", path="/")
        invalid = client.get("/api/v1/auth/aoitalk/current")
        assert invalid.status_code == 401
        set_cookies = invalid.headers.get_list("set-cookie")
        assert any(item.startswith("__Host-studio_access=") and "Max-Age=0" in item for item in set_cookies)


def test_cookie_and_authorization_mixed_or_duplicate_authorization_fail_closed() -> None:
    with TestClient(_app(), base_url=ORIGIN) as client:
        _complete(client)
        mixed = client.get(
            "/api/v1/auth/aoitalk/current",
            headers={"Authorization": "Bearer synthetic-bearer"},
        )
        assert mixed.status_code == 401
        duplicate = client.get(
            "/api/v1/auth/aoitalk/current",
            headers=[("Authorization", "Bearer one"), ("Authorization", "Bearer two")],
        )
        assert duplicate.status_code == 401
        assert "set-cookie" not in duplicate.headers
        assert client.get("/api/v1/auth/aoitalk/current").status_code == 200
