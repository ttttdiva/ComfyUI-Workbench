"""Identity Strategy Profile / reference-trait fake evidence."""

from __future__ import annotations

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from generation_studio.core import InMemoryCoreStore
from generation_studio.domain import DomainError, IdentityStrategyProfile, MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


def _refs(store: InMemoryCoreStore, scope: ScopeContext) -> list[dict[str, object]]:
    values: list[dict[str, object]] = []
    for index, role in enumerate(("face", "body", "style")):
        asset_id = opaque_id("ast")
        store.register_asset({"asset_id": asset_id, "workspace_id": scope.workspace_id, "project_id": scope.project_id})
        values.append({"asset_id": asset_id, "role": role, "traits": ("trait-face" if index == 0 else "trait-shared",), "weight": 0.75, "approved": True, "rejected": False})
    return values


def test_identity_strategy_rejects_llm_or_arbitrary_model_ids() -> None:
    common = {
        "identity_version_id": opaque_id("idv"),
        "workspace_id": opaque_id("wsp"),
        "project_id": opaque_id("prj"),
        "workflow_version_id": opaque_id("wfv"),
        "adapter_id": "adapter",
    }
    with pytest.raises(ValueError, match="generation model"):
        IdentityStrategyProfile(**common, model_id="lmd_assistant")
    with pytest.raises(ValueError, match="generation model"):
        IdentityStrategyProfile(**common, model_id="model/arbitrary")


@pytest.mark.asyncio
async def test_strategy_requires_verified_calibration_and_compatibility() -> None:
    scope = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue(), require_identity_strategy=True)
    refs = _refs(store, scope)
    pack = await store.create_identity_pack(scope, {"label": "identity", "references": refs})
    version = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    assert version.references[0].traits == ("trait-face",)
    with pytest.raises(DomainError, match="strategy"):
        await store.publish_identity_version(scope, pack.pack_id, version.version_id)

    profile = await store.create_identity_strategy_profile(
        scope,
        version.version_id,
        {
            "adapter_id": "adapter/sdxl",
            "model_id": "gmd_sdxltest",
            "workflow_version_id": opaque_id("wfv"),
            "slot_assignments": [{"slot": "subject-main", "reference_ids": [version.references[0].reference_id], "weight": 0.8}],
        },
    )
    with pytest.raises(DomainError, match="verified"):
        await store.publish_identity_version(scope, pack.pack_id, version.version_id, strategy_profile_id=profile.strategy_profile_id)
    profile = await store.verify_identity_strategy_profile(scope, profile.strategy_profile_id, calibration_results={"score": 0.92, "seed": 7}, compatibility={"workflow": "verified"})
    assert profile.publishable is True
    assert profile.slot_assignments[0].weight == 0.8
    published = await store.publish_identity_version(scope, pack.pack_id, version.version_id, strategy_profile_id=profile.strategy_profile_id)
    assert published.status == "published"
    assert published.strategy_profile_id == profile.strategy_profile_id
    assert len(published.checksum) == 64


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("result", "message"),
    [
        ({"exists": False, "enabled": True, "compatible": True}, "unknown"),
        ({"exists": True, "enabled": False, "compatible": True}, "disabled"),
        ({"exists": True, "enabled": True, "compatible": False}, "incompatible"),
        (
            {
                "exists": True,
                "enabled": True,
                "compatible": True,
                "adapter_id": "wad_other",
            },
            "mismatch",
        ),
    ],
)
async def test_strategy_registry_gate_rejects_unknown_disabled_or_mismatched_entries(result: dict[str, object], message: str) -> None:
    scope = _scope()
    store = InMemoryCoreStore(
        InMemoryRunQueue(),
        require_identity_strategy=True,
        identity_registry_resolver=lambda _scope, _profile: result,
    )
    refs = _refs(store, scope)
    pack = await store.create_identity_pack(scope, {"label": "registry-gate", "references": refs})
    version = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    profile = await store.create_identity_strategy_profile(
        scope,
        version.version_id,
        {"adapter_id": "wad_identity", "model_id": "gmd_identity", "workflow_version_id": opaque_id("wfv")},
    )
    with pytest.raises(DomainError, match=message):
        await store.verify_identity_strategy_profile(
            scope,
            profile.strategy_profile_id,
            calibration_results={"score": 0.9},
            compatibility={"status": "measured"},
            idempotency_key=f"registry-gate-{message}",
        )


@pytest.mark.asyncio
async def test_strategy_publish_rechecks_registry_after_verification() -> None:
    scope = _scope()
    valid = {
        "exists": True,
        "enabled": True,
        "compatible": True,
        "adapter_id": "wad_identity",
        "model_id": "gmd_identity",
        "workflow_version_id": "wfv_identity",
    }
    store = InMemoryCoreStore(
        InMemoryRunQueue(),
        require_identity_strategy=True,
        identity_registry_resolver=lambda _scope, profile: {
            **valid,
            "workflow_version_id": profile.workflow_version_id,
        },
    )
    refs = _refs(store, scope)
    pack = await store.create_identity_pack(scope, {"label": "publish-gate", "references": refs})
    version = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    profile = await store.create_identity_strategy_profile(
        scope,
        version.version_id,
        {"adapter_id": "wad_identity", "model_id": "gmd_identity", "workflow_version_id": opaque_id("wfv")},
    )
    profile = await store.verify_identity_strategy_profile(
        scope,
        profile.strategy_profile_id,
        calibration_results={"score": 0.95},
        compatibility={"status": "measured"},
        idempotency_key="registry-publish-verify",
    )
    store.identity_registry_resolver = lambda _scope, _profile: {"exists": True, "enabled": False, "compatible": True}
    with pytest.raises(DomainError, match="disabled"):
        await store.publish_identity_version(
            scope,
            pack.pack_id,
            version.version_id,
            strategy_profile_id=profile.strategy_profile_id,
            idempotency_key="registry-publish",
        )


@pytest.mark.asyncio
async def test_strategy_profile_is_scope_bound_and_reloadable_from_maps() -> None:
    scope = _scope()
    other = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue(), require_identity_strategy=True)
    refs = _refs(store, scope)
    pack = await store.create_identity_pack(scope, {"label": "identity", "references": refs})
    version = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    profile = await store.create_identity_strategy_profile(
        scope,
        version.version_id,
        {"adapter_id": "adapter", "model_id": "gmd_modeltest", "workflow_version_id": opaque_id("wfv")},
    )
    assert (await store.get_identity_strategy_profile(scope, profile.strategy_profile_id)).checksum == profile.checksum
    with pytest.raises(Exception):
        await store.get_identity_strategy_profile(other, profile.strategy_profile_id)


@pytest.mark.asyncio
async def test_strategy_can_pin_optional_lora_and_reference_strength() -> None:
    scope = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue())
    refs = _refs(store, scope)
    lora_id = opaque_id("ast")
    store.register_asset({"asset_id": lora_id, "workspace_id": scope.workspace_id, "project_id": scope.project_id})
    pack = await store.create_identity_pack(scope, {"label": "identity", "references": refs})
    version = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    profile = await store.create_identity_strategy_profile(
        scope,
        version.version_id,
        {"adapter_id": "adapter", "model_id": "gmd_modeltest", "workflow_version_id": opaque_id("wfv"), "reference_strength": 0.55, "lora_asset_id": lora_id},
    )
    assert profile.reference_strength == 0.55
    assert profile.lora_asset_id == lora_id


def test_strategy_api_roundtrip_preserves_traits_slots_and_checksums() -> None:
    from fastapi.testclient import TestClient

    from apps.api.main import create_app
    from generation_studio.comfy import ComfyCapabilities, FakeComfyAdapter

    scope = _scope()

    class VerifiedFakeComfyAdapter(FakeComfyAdapter):
        async def capabilities(self) -> ComfyCapabilities:
            return ComfyCapabilities("fake-contract", "fake-object-info", ("FakeSampler",), available=True)

    app = create_app(scope=scope, queue=InMemoryRunQueue(), adapter=VerifiedFakeComfyAdapter())
    png_fixture = (
        b"\x89PNG\r\n\x1a\n" + (13).to_bytes(4, "big") + b"IHDR" + (1).to_bytes(4, "big") + (1).to_bytes(4, "big") + bytes([8, 2, 0, 0, 0]) + b"\x00\x00\x00\x00"
    )
    with TestClient(app) as client:
        assets: list[str] = []
        for index in range(3):
            response = client.post("/api/v1/assets/upload", content=png_fixture + bytes([index]), headers={"content-type": "image/png"})
            assert response.status_code == 201, response.text
            assets.append(response.json()["asset_id"])
        refs = [
            {"asset_id": assets[0], "role": "face", "traits": ["freckles"], "weight": 0.9, "decision": "approved"},
            {"asset_id": assets[1], "role": "body", "traits": ["tall"], "weight": 0.7, "decision": "approved"},
            {"asset_id": assets[2], "role": "style", "traits": ["soft-light"], "weight": 0.5, "decision": "approved"},
        ]
        created = client.post("/api/v1/identity-packs", json={"workspace_id": scope.workspace_id, "project_id": scope.project_id, "label": "api-identity", "references": refs})
        assert created.status_code == 201, created.text
        pack = created.json()
        assert pack["references"][0]["traits"] == ["freckles"]
        version_response = client.post(f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions", json={"references": refs})
        assert version_response.status_code == 201, version_response.text
        version = version_response.json()
        ref_ids = [item["reference_id"] for item in version["references"]]
        profile_response = client.post(
            f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions/{version['identity_version_id']}/strategy-profiles",
            json={
                "adapter_id": "adapter/fake",
                "model_id": "gmd_fakeidentity",
                "workflow_version_id": opaque_id("wfv"),
                "reference_strength": 0.8,
                "slot_assignments": [{"slot": "subject-main", "reference_ids": [ref_ids[0]], "weight": 0.9}],
                "idempotency_key": "identity-create-001",
            },
        )
        assert profile_response.status_code == 201, profile_response.text
        profile = profile_response.json()
        assert profile["slot_assignments"][0]["weight"] == 0.9
        replay_profile = client.post(
            f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions/{version['identity_version_id']}/strategy-profiles",
            json={
                "adapter_id": "adapter/fake",
                "model_id": "gmd_fakeidentity",
                "workflow_version_id": profile["workflow_version_id"],
                "reference_strength": 0.8,
                "slot_assignments": [{"slot": "subject-main", "reference_ids": [ref_ids[0]], "weight": 0.9}],
                "idempotency_key": "identity-create-001",
            },
        )
        assert replay_profile.status_code == 201 and replay_profile.json()["strategy_profile_id"] == profile["strategy_profile_id"]
        conflict_profile = client.post(
            f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions/{version['identity_version_id']}/strategy-profiles",
            json={
                "adapter_id": "adapter/changed",
                "model_id": "gmd_changedidentity",
                "workflow_version_id": profile["workflow_version_id"],
                "idempotency_key": "identity-create-001",
            },
        )
        assert conflict_profile.status_code == 409
        verify = client.post(
            f"/api/v1/identity-strategy-profiles/{profile['strategy_profile_id']}/verify",
            json={"calibration_results": {"score": 0.91}, "compatibility": {"status": "measured"}, "idempotency_key": "identity-verify-001"},
        )
        assert verify.status_code == 200, verify.text
        assert verify.json()["calibration_status"] == "verified"
        verify_replay = client.post(
            f"/api/v1/identity-strategy-profiles/{profile['strategy_profile_id']}/verify",
            json={"calibration_results": {"score": 0.91}, "compatibility": {"status": "measured"}, "idempotency_key": "identity-verify-001"},
        )
        assert verify_replay.status_code == 200 and verify_replay.json()["checksum"] == verify.json()["checksum"]
        published = client.post(
            f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions/{version['identity_version_id']}/publish",
            json={"strategy_profile_id": profile["strategy_profile_id"], "idempotency_key": "identity-publish-001"},
        )
        assert published.status_code == 200, published.text
        body = published.json()
        assert body["strategy_profile_id"] == profile["strategy_profile_id"]
        assert len(body["checksum"]) == 64
        publish_replay = client.post(
            f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions/{version['identity_version_id']}/publish",
            json={"strategy_profile_id": profile["strategy_profile_id"], "idempotency_key": "identity-publish-001"},
        )
        assert publish_replay.status_code == 200 and publish_replay.json()["checksum"] == body["checksum"]
        missing_publish_body = client.post(
            f"/api/v1/identity-packs/{pack['identity_pack_id']}/versions/{version['identity_version_id']}/publish",
        )
        assert missing_publish_body.status_code == 422
