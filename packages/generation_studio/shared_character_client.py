"""41共有キャラクターの読取専用クライアント。"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import httpx
from generation_studio.shared_character_contract import (
    CONTRACT_VERSION,
    SharedCharactersError,
    verify_adopted_payload,
)


class SharedCharacterClientError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def normalize_base_url(value: str) -> str:
    try:
        parsed = urlsplit(value.strip())
        port = parsed.port
    except ValueError as exc:
        raise SharedCharacterClientError("invalid_config", "接続先URLが不正です") from exc
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise SharedCharacterClientError("invalid_config", "接続先URLが不正です")
    host = parsed.hostname.lower()
    if ":" in host:
        host = f"[{host}]"
    scheme = parsed.scheme.lower()
    suffix = f":{port}" if port and port != (443 if scheme == "https" else 80) else ""
    return f"{scheme}://{host}{suffix}"


def _uuid(value: str) -> str:
    try:
        if not isinstance(value, str) or str(uuid.UUID(value)) != value:
            raise ValueError()
    except (ValueError, TypeError, AttributeError) as exc:
        raise SharedCharacterClientError("invalid_payload", "IDが不正です") from exc
    return value


class SharedCharacterClient:
    def __init__(self, base_url: str | None, token_file: str | None, *, transport: httpx.BaseTransport | None = None, timeout: float = 10.0):
        self.base_url = normalize_base_url(base_url) if base_url else None
        self.token_file = token_file
        self.transport = transport
        self.timeout = timeout

    @classmethod
    def from_env(cls, **kwargs):
        return cls(os.getenv("GENERATION_STUDIO_AOITALK_SHARED_CHARACTERS_URL"), os.getenv("GENERATION_STUDIO_AOITALK_SHARED_CHARACTERS_TOKEN_FILE"), **kwargs)

    def _token(self) -> str:
        if not self.base_url or not self.token_file:
            raise SharedCharacterClientError("not_configured", "41接続が設定されていません")
        try:
            token = Path(self.token_file).read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as exc:
            raise SharedCharacterClientError("unavailable", "41認証情報を読み取れません") from exc
        if not token or "\n" in token or "\r" in token:
            raise SharedCharacterClientError("unavailable", "41認証情報を読み取れません")
        return token

    def _send(self, client: httpx.Client, method: str, path: str, **kwargs) -> tuple[dict, str]:
        try:
            response = client.request(method, "/api/shared-characters" + path, **kwargs)
        except httpx.HTTPError as exc:
            raise SharedCharacterClientError("unavailable", "41に接続できません") from exc
        return self._parse(response)

    def _parse(self, response: httpx.Response) -> tuple[dict, str]:
        if response.status_code == 404:
            raise SharedCharacterClientError("not_found", "41の対象が見つかりません")
        if response.status_code in (401, 403):
            raise SharedCharacterClientError("forbidden", "41の認証または権限を確認してください")
        if response.status_code == 503:
            raise SharedCharacterClientError("unavailable", "41のサービスを利用できません")
        if response.status_code != 200:
            raise SharedCharacterClientError("upstream_error", "41が要求を処理できませんでした")
        try:
            body = response.json()
        except ValueError as exc:
            raise SharedCharacterClientError("invalid_response", "41の応答が不正です") from exc
        owner = response.headers.get("X-Shared-Character-Owner-Id")
        if not isinstance(body, dict) or not owner or body.get("contract_version") != CONTRACT_VERSION:
            raise SharedCharacterClientError("invalid_response", "41の応答が不正です")
        return body, owner

    def _request(self, method: str, path: str, **kwargs) -> dict:
        token = self._token()
        with httpx.Client(base_url=self.base_url, headers={"Authorization": "Bearer " + token}, transport=self.transport, timeout=self.timeout, follow_redirects=False) as client:
            context, owner = self._send(client, "GET", "/context")
            if context.get("canonical_owner") != "41" or context.get("owner_user_id") != owner:
                raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
            if path == "/context":
                return context
            body, response_owner = self._send(client, method, path, **kwargs)
            if response_owner != owner:
                raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
            body["_connection_owner_user_id"] = owner
            return body

    def context(self) -> dict:
        return self._request("GET", "/context")

    def list_profiles(self) -> dict:
        return self._request("GET", "/profiles")

    def get_head(self, shared_id: str) -> dict:
        return self._request("GET", "/profiles/" + _uuid(shared_id))

    def get_revision(self, revision_id: str) -> dict:
        result = self._request("GET", "/revisions/" + _uuid(revision_id))
        self._verify_revision(result, revision_id)
        return result

    @staticmethod
    def _verify_revision(result: dict, revision_id: str) -> None:
        revision = result.get("revision")
        try:
            if not isinstance(revision, dict) or revision.get("revision_id") != revision_id:
                raise ValueError()
            profile = verify_adopted_payload(revision.get("profile"), revision.get("revision"), revision.get("canonical_checksum"))
            if revision.get("shared_id") != profile.shared_id:
                raise ValueError()
        except (SharedCharactersError, ValueError) as exc:
            raise SharedCharacterClientError("invalid_response", "41のrevisionを検証できません") from exc

    def get_revision_by_number(self, shared_id: str, number: int) -> dict:
        """版番号で過去版を取得する。旧41では head から revision chain を辿る。"""
        shared_id = _uuid(shared_id)
        if type(number) is not int or not 1 <= number <= 2**53 - 1:
            raise SharedCharacterClientError("invalid_payload", "版番号が不正です")
        token = self._token()
        with httpx.Client(base_url=self.base_url, headers={"Authorization": "Bearer " + token}, transport=self.transport, timeout=self.timeout, follow_redirects=False) as client:
            context, owner = self._send(client, "GET", "/context")
            if context.get("canonical_owner") != "41" or context.get("owner_user_id") != owner:
                raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")

            def fetch(path: str) -> dict:
                body, response_owner = self._send(client, "GET", path)
                if response_owner != owner:
                    raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
                return body

            def accept(result: dict) -> dict:
                revision = result.get("revision")
                if not isinstance(revision, dict) or revision.get("shared_id") != shared_id or revision.get("revision") != number:
                    raise SharedCharacterClientError("invalid_response", "41のrevisionを検証できません")
                self._verify_revision(result, revision.get("revision_id"))
                result["_connection_owner_user_id"] = owner
                return result

            try:
                response = client.get(f"/api/shared-characters/profiles/{shared_id}/revisions/{number}")
            except httpx.HTTPError as exc:
                raise SharedCharacterClientError("unavailable", "41に接続できません") from exc
            if response.status_code != 404 or self._is_domain_error(response):
                body, response_owner = self._parse(response)
                if response_owner != owner:
                    raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
                return accept(body)
            # 版番号APIを持たない41では、head から previous_revision_id を辿る。
            head = fetch("/profiles/" + shared_id)
            head_number = head.get("head_revision")
            if type(head_number) is not int or head.get("shared_id") != shared_id:
                raise SharedCharacterClientError("invalid_response", "41の応答が不正です")
            if number > head_number:
                raise SharedCharacterClientError("not_found", "41の対象が見つかりません")
            revision_id = head.get("head_revision_id")
            for expected in range(head_number, number - 1, -1):
                result = fetch("/revisions/" + _uuid(revision_id))
                revision = result.get("revision")
                if not isinstance(revision, dict) or revision.get("revision") != expected or revision.get("shared_id") != shared_id:
                    raise SharedCharacterClientError("invalid_response", "41のrevision chainが不正です")
                if expected == number:
                    return accept(result)
                revision_id = revision.get("previous_revision_id")
            raise SharedCharacterClientError("not_found", "41の対象が見つかりません")

    @staticmethod
    def _is_domain_error(response: httpx.Response) -> bool:
        try:
            body = response.json()
        except ValueError:
            return False
        return isinstance(body, dict) and body.get("contract_version") == CONTRACT_VERSION

    def check_update(self, shared_id: str, adopted_revision: int) -> dict:
        return self._request("POST", "/check-update", json={"shared_id": _uuid(shared_id), "adopted_revision": adopted_revision})

    def check_update_with_revision(self, shared_id: str, adopted_revision: int) -> dict:
        shared_id = _uuid(shared_id)
        token = self._token()
        with httpx.Client(base_url=self.base_url, headers={"Authorization": "Bearer " + token}, transport=self.transport, timeout=self.timeout, follow_redirects=False) as client:
            context, owner = self._send(client, "GET", "/context")
            if context.get("canonical_owner") != "41" or context.get("owner_user_id") != owner:
                raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
            update, response_owner = self._send(client, "POST", "/check-update", json={"shared_id": shared_id, "adopted_revision": adopted_revision})
            if response_owner != owner:
                raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
            update["_connection_owner_user_id"] = owner
            if update.get("has_update") and update.get("head_revision_id"):
                rid = _uuid(update["head_revision_id"])
                result, response_owner = self._send(client, "GET", "/revisions/" + rid)
                if response_owner != owner:
                    raise SharedCharacterClientError("owner_mismatch", "41の接続先所有者が一致しません")
                self._verify_revision(result, rid)
                update["head"] = result["revision"]
            return update
