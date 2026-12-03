"""保存中のHTTP停止後にも同じ冪等keyでDB正本から再試行する。"""

from __future__ import annotations

import asyncio

import pytest

from generation_studio.assistant_editing import (
    AssistantEditingService,
    AssistantNotFound,
    InMemoryAssistantStore,
)
from generation_studio.creative_prompt import ImageCreativePrompt
from generation_studio.domain import MembershipRole, ScopeContext


@pytest.mark.asyncio
@pytest.mark.parametrize("committed_before_cancel", [False, True])
async def test_cancelled_save_does_not_leave_uncommitted_idempotency_cache(committed_before_cancel):
    entered = asyncio.Event()

    class AuthoritativeStore(InMemoryAssistantStore):
        def __init__(self):
            super().__init__()
            self.durable = {}
            self.saves = 0

        async def save_proposal(self, scope, proposal):
            self.saves += 1
            if self.saves == 1:
                if committed_before_cancel:
                    self.durable[proposal.proposal_id] = proposal
                entered.set()
                await asyncio.Event().wait()
            self.durable[proposal.proposal_id] = proposal
            return proposal

        async def get_proposal(self, scope, proposal_id):
            if proposal_id not in self.durable:
                raise AssistantNotFound(proposal_id)
            self.proposals[proposal_id] = self.durable[proposal_id]
            return await super().get_proposal(scope, proposal_id)

        async def find_proposal_by_idempotency(self, scope, session_id, key):
            return next((p for p in self.durable.values() if p.session_id == session_id and p.idempotency_key == key), None)

    store = AuthoritativeStore()
    service = AssistantEditingService(store, allow_provider_fallback=True)
    scope = ScopeContext(principal_id="prn_cancel_fixture", session_id="ses_cancel_fixture", workspace_id="wsp_cancel_fixture", project_id="prj_cancel_fixture", role=MembershipRole.OWNER)
    artifact = await service.create_artifact(scope, "image", ImageCreativePrompt(positive="Synthetic geometric character"))
    session = await service.create_session(scope, artifact.artifact_id)

    async def propose():
        return await service.propose_edit(scope, session.session_id, "Warm the lighting", base_revision_id=artifact.current_revision_id, base_revision_checksum=artifact.current_revision_checksum, idempotency_key="same-cancelled-save-key")

    pending = asyncio.create_task(propose())
    await asyncio.wait_for(entered.wait(), timeout=2)
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert not store._idempotency
    assert not store.proposals
    retried = await propose()
    assert retried.proposal_id in store.durable
    assert len(store.durable) == 1
    assert (await propose()).proposal_id == retried.proposal_id
    assert len(await store.list_turns(scope, session.session_id)) == 2
    assert (await service.get_artifact(scope, artifact.artifact_id)).current_revision_id == artifact.current_revision_id
