import httpx
import pytest
from generation_studio.shared_character_client import (
    SharedCharacterClient,
    SharedCharacterClientError,
    normalize_base_url,
)
from generation_studio.shared_character_contract import (
    SharedCharactersError,
    validate_shared_profile,
    verify_adopted_payload,
)

PROFILE = {
    "shared_id": "12345678-1234-1234-1234-123456789abc", "kind": "general", "base_shared_id": None,
    "management_name": "管理表示名_合成テスト太郎", "name": "合成テスト太郎", "aliases": ["合成別名"],
    "description": "合成の基本設定", "personality_summary": "合成の人格要約", "tone": "合成の口調",
    "example_messages": "合成の例", "appearance": "合成の基本外見",
    "representative_asset": {"asset_id": "asset-synthetic-001", "asset_kind": "image", "asset_sha256": "a" * 64, "asset_size": 1234}, "owner": "41",
}
# 41 tests/unit/test_shared_characters.py の _profile を固定 UUID にし、41 contract.py で計算。
CHECKSUM = "855045fa26648f2b367e37474f32540eff2000bdced731fb02471b023278b0d4"
RID = "87654321-4321-4321-4321-cba987654321"


def test_41_fixture_checksum_and_validation():
    assert validate_shared_profile(PROFILE).canonical_checksum(1) == CHECKSUM
    assert verify_adopted_payload(PROFILE, 1, CHECKSUM).name == "合成テスト太郎"
    with pytest.raises(SharedCharactersError):
        verify_adopted_payload({**PROFILE, "voice": "private"}, 1, CHECKSUM)
    with pytest.raises(SharedCharactersError):
        verify_adopted_payload(PROFILE, 2, CHECKSUM)


def test_client_verifies_revision_and_owner(tmp_path):
    token = tmp_path / "token"
    token.write_text("test-token", encoding="utf-8")
    def handler(request):
        assert request.headers["authorization"] == "Bearer test-token"
        if request.url.path.endswith("/context"):
            body = {"canonical_owner": "41", "owner_user_id": "owner", "contract_version": "shared-characters/v1"}
        else:
            body = {"contract_version": "shared-characters/v1", "revision": {"revision_id": RID, "shared_id": PROFILE["shared_id"], "revision": 1, "canonical_checksum": CHECKSUM, "profile": PROFILE}}
        return httpx.Response(200, json=body, headers={"X-Shared-Character-Owner-Id": "owner"})
    client = SharedCharacterClient("HTTP://Example.COM:80/", str(token), transport=httpx.MockTransport(handler))
    assert client.base_url == "http://example.com"
    assert client.get_revision(RID)["_connection_owner_user_id"] == "owner"


def test_client_rejects_wrong_owner_and_redirect(tmp_path):
    token = tmp_path / "token"
    token.write_text("test", encoding="utf-8")
    def handler(request):
        if request.url.path.endswith("/context"):
            return httpx.Response(200, json={"canonical_owner": "41", "owner_user_id": "owner", "contract_version": "shared-characters/v1"}, headers={"X-Shared-Character-Owner-Id": "owner"})
        return httpx.Response(200, json={"contract_version": "shared-characters/v1"}, headers={"X-Shared-Character-Owner-Id": "other"})
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(handler))
    with pytest.raises(SharedCharacterClientError, match="所有者") as error:
        client.list_profiles()
    assert error.value.code == "owner_mismatch"
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(lambda _: httpx.Response(302, headers={"Location": "http://other"})))
    with pytest.raises(SharedCharacterClientError) as error:
        client.context()
    assert error.value.code == "upstream_error"


def test_configuration_and_url_validation():
    with pytest.raises(SharedCharacterClientError) as error:
        SharedCharacterClient(None, None).context()
    assert error.value.code == "not_configured"
    with pytest.raises(SharedCharacterClientError):
        normalize_base_url("https://user:password@example.com")


def test_client_rejects_tampering_and_unreachable(tmp_path):
    token = tmp_path / "token"
    token.write_text("test", encoding="utf-8")
    def handler(request):
        if request.url.path.endswith("/context"):
            body = {"canonical_owner": "41", "owner_user_id": "owner", "contract_version": "shared-characters/v1"}
        else:
            body = {"contract_version": "shared-characters/v1", "revision": {"revision_id": RID, "shared_id": PROFILE["shared_id"], "revision": 1, "canonical_checksum": CHECKSUM, "profile": {**PROFILE, "name": "改ざん"}}}
        return httpx.Response(200, json=body, headers={"X-Shared-Character-Owner-Id": "owner"})
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(handler))
    with pytest.raises(SharedCharacterClientError) as error:
        client.get_revision(RID)
    assert error.value.code == "invalid_response"
    def unreachable(request):
        raise httpx.ConnectError("unreachable", request=request)
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(unreachable))
    with pytest.raises(SharedCharacterClientError) as error:
        client.context()
    assert error.value.code == "unavailable"


def test_update_uses_one_context_and_fetches_revision_only_when_changed(tmp_path):
    token = tmp_path / "token"
    token.write_text("test", encoding="utf-8")
    calls = []
    changed = False
    def handler(request):
        calls.append(request.url.path)
        body = {"contract_version": "shared-characters/v1"}
        if request.url.path.endswith("/context"):
            body.update(canonical_owner="41", owner_user_id="owner")
        elif request.url.path.endswith("/check-update"):
            body.update(has_update=changed, head_revision_id=RID)
        else:
            body["revision"] = {"revision_id": RID, "shared_id": PROFILE["shared_id"], "revision": 1, "canonical_checksum": CHECKSUM, "profile": PROFILE}
        return httpx.Response(200, json=body, headers={"X-Shared-Character-Owner-Id": "owner"})
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(handler))
    assert "head" not in client.check_update_with_revision(PROFILE["shared_id"], 1)
    assert [p.rsplit("/", 1)[-1] for p in calls] == ["context", "check-update"]
    calls.clear()
    changed = True
    assert client.check_update_with_revision(PROFILE["shared_id"], 0)["head"]["revision_id"] == RID
    assert [p.rsplit("/", 1)[-1] for p in calls] == ["context", "check-update", RID]


def _numbered_handler(seen, *, route=True):
    profile2 = {**PROFILE, "appearance": "合成の更新外見"}
    revisions = {
        RID: {"revision_id": RID, "shared_id": PROFILE["shared_id"], "revision": 1, "previous_revision_id": None, "canonical_checksum": CHECKSUM, "profile": PROFILE},
        "11111111-2222-3333-4444-555555555555": {"revision_id": "11111111-2222-3333-4444-555555555555", "shared_id": PROFILE["shared_id"], "revision": 2, "previous_revision_id": RID, "canonical_checksum": validate_shared_profile(profile2).canonical_checksum(2), "profile": profile2},
    }
    def handler(request):
        path = request.url.path.removeprefix("/api/shared-characters")
        seen.append(path)
        owner = {"X-Shared-Character-Owner-Id": "owner"}
        if path == "/context":
            return httpx.Response(200, json={"canonical_owner": "41", "owner_user_id": "owner", "contract_version": "shared-characters/v1"}, headers=owner)
        if path.startswith("/profiles/") and "/revisions/" in path:
            if not route:
                return httpx.Response(404, json={"detail": "Not Found"})
            number = int(path.rsplit("/", 1)[1])
            match = [r for r in revisions.values() if r["revision"] == number]
            if not match:
                return httpx.Response(404, json={"error": {"code": "not_found"}, "contract_version": "shared-characters/v1"}, headers=owner)
            return httpx.Response(200, json={"revision": match[0], "contract_version": "shared-characters/v1"}, headers=owner)
        if path.startswith("/profiles/"):
            return httpx.Response(200, json={"shared_id": PROFILE["shared_id"], "head_revision": 2, "head_revision_id": "11111111-2222-3333-4444-555555555555", "head_checksum": "c" * 64, "contract_version": "shared-characters/v1"}, headers=owner)
        if path.startswith("/revisions/"):
            return httpx.Response(200, json={"revision": revisions[path.rsplit("/", 1)[1]], "contract_version": "shared-characters/v1"}, headers=owner)
        return httpx.Response(500)
    return handler


def test_client_fetches_old_revision_by_number(tmp_path):
    token = tmp_path / "token"
    token.write_text("test", encoding="utf-8")
    seen = []
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(_numbered_handler(seen)))
    result = client.get_revision_by_number(PROFILE["shared_id"], 1)
    assert result["revision"]["revision_id"] == RID and result["_connection_owner_user_id"] == "owner"
    assert seen == ["/context", f"/profiles/{PROFILE['shared_id']}/revisions/1"]
    with pytest.raises(SharedCharacterClientError) as error:
        client.get_revision_by_number(PROFILE["shared_id"], 3)
    assert error.value.code == "not_found"
    with pytest.raises(SharedCharacterClientError) as error:
        client.get_revision_by_number(PROFILE["shared_id"], 0)
    assert error.value.code == "invalid_payload"


def test_client_walks_revision_chain_when_41_lacks_number_route(tmp_path):
    token = tmp_path / "token"
    token.write_text("test", encoding="utf-8")
    seen = []
    client = SharedCharacterClient("http://localhost", str(token), transport=httpx.MockTransport(_numbered_handler(seen, route=False)))
    result = client.get_revision_by_number(PROFILE["shared_id"], 1)
    assert result["revision"]["revision"] == 1 and result["revision"]["profile"]["appearance"] == "合成の基本外見"
    assert seen[-2:] == ["/revisions/11111111-2222-3333-4444-555555555555", f"/revisions/{RID}"]
    with pytest.raises(SharedCharacterClientError) as error:
        client.get_revision_by_number(PROFILE["shared_id"], 3)
    assert error.value.code == "not_found"
