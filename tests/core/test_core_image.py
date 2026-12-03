"""Core Image fake evidence (no PostgreSQL/Comfy runtime required)."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pytest

from generation_studio.core import InMemoryCoreStore
from generation_studio.comfy import ComfyCapabilities
from generation_studio.domain import IdempotencyConflict, MembershipRole, ScopeContext, opaque_id
from generation_studio.queue import InMemoryRunQueue


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


@pytest.mark.asyncio
async def test_core_batch_is_six_runs_and_concurrent_idempotent() -> None:
    scope = _scope()
    queue = InMemoryRunQueue()
    store = InMemoryCoreStore(queue)
    assets = [opaque_id("ast") for _ in range(3)]
    for asset_id in assets:
        store.register_asset({"asset_id": asset_id, "workspace_id": scope.workspace_id, "project_id": scope.project_id})
    refs = [{"asset_id": asset_id, "role": "face", "approved": True, "rejected": False} for asset_id in assets]
    pack = await store.create_identity_pack(scope, {"label": "character", "references": refs})
    version = await store.create_identity_version(scope, pack.pack_id, {"references": refs})
    version = await store.publish_identity_version(scope, pack.pack_id, version.version_id)
    assert version.status == "published"
    pattern_ids = []
    for _ in range(3):
        pattern = await store.create_pattern(scope, {"label": "pattern", "definition": {"character_slots": ["slot_main"]}})
        pattern_ids.append(pattern.latest_version_id)
    profile = await store.create_render_profile(
        scope,
        {"label": "profile", "workflow_version_id": opaque_id("wfv"), "capability_ids": []},
        ComfyCapabilities("fake-contract", "fake-object-info", available=True),
    )
    plan = await store.preview_compose(scope, {"identity_version_id": version.version_id, "pattern_version_ids": pattern_ids, "render_profile_id": profile.profile_id, "seeds": [1, 2]})

    results = await asyncio.gather(*[store.create_batch(scope, {"compose_plan_id": plan.compose_id, "idempotency_key": "same-batch-key"}) for _ in range(50)])
    assert len({result.batch_id for result in results}) == 1
    assert len(results[0].items) == 6
    with pytest.raises(IdempotencyConflict):
        await store.create_batch(scope, {"compose_plan_id": plan.compose_id, "idempotency_key": "same-batch-key", "extra": "different"})


@pytest.mark.asyncio
async def test_core_scope_isolation() -> None:
    owner = _scope()
    other = _scope()
    store = InMemoryCoreStore(InMemoryRunQueue())
    refs = [{"asset_id": opaque_id("ast"), "role": "face", "approved": True, "rejected": False} for _ in range(3)]
    pack = await store.create_identity_pack(owner, {"label": "private", "references": refs})
    with pytest.raises(Exception):
        await store.get_identity_pack(other, pack.pack_id)
