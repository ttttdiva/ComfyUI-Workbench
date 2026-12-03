"""Prompt jobのleaseで保護したMuse native状態。"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from .llm import ProviderUnavailable, StaleJobLease
from .models import PromptGenerationJobRecord


class NativeJobStore:
    def __init__(self, session_factory: Any, *, job_id: str, workspace_id: str,
                 project_id: str | None, principal_id: str, lease_owner: str, fencing_token: int):
        if not all(isinstance(v, str) and v for v in (job_id, workspace_id, principal_id, lease_owner)) or type(fencing_token) is not int:
            raise ValueError("invalid native job binding")
        self.session_factory = session_factory
        self.job_id, self.workspace_id, self.project_id = job_id, workspace_id, project_id
        self.principal_id, self.lease_owner, self.fencing_token = principal_id, lease_owner, fencing_token

    async def _apply(self, action):
        async with self.session_factory() as session, session.begin():
            query = select(PromptGenerationJobRecord).where(
                PromptGenerationJobRecord.id == self.job_id,
                PromptGenerationJobRecord.workspace_id == self.workspace_id,
                PromptGenerationJobRecord.project_id == self.project_id,
                PromptGenerationJobRecord.principal_id == self.principal_id,
            ).with_for_update()
            row = (await session.execute(query)).scalar_one_or_none()
            if row is None or row.status != "running" or row.cancel_requested or row.lease_owner != self.lease_owner or row.fencing_token != self.fencing_token:
                raise StaleJobLease("native Muse job lease was fenced")
            expiry = row.lease_expires_at
            if expiry is None or (expiry.replace(tzinfo=UTC) if expiry.tzinfo is None else expiry) <= datetime.now(UTC):
                raise StaleJobLease("native Muse job lease expired")
            state = deepcopy(row.muse_native_state or {})
            result, changed = action(state)
            if changed:
                row.muse_native_state = state
            return result

    async def get_recovery(self):
        return await self._apply(lambda s: (deepcopy(s.get("recovery")), False))

    async def get_session(self):
        return await self._apply(lambda s: (deepcopy(s.get("session")), False))

    async def claim_session(self):
        def action(s):
            if "recovery" in s: raise ProviderUnavailable("Muse recovery session creation forbidden")
            if "session" in s and s["session"] != {"state": "not_created"}: return False, False
            s["session"] = {"state": "creating"}
            return True, True
        return await self._apply(action)

    async def mark_session_not_created(self):
        def action(s):
            if s.get("session") != {"state": "creating"}: raise ProviderUnavailable("Muse session claim mismatch")
            s["session"] = {"state": "not_created"}
            return None, True
        return await self._apply(action)

    async def finish_session(self, session_id: str):
        def action(s):
            if s.get("session") != {"state": "creating"}: raise ProviderUnavailable("Muse session claim mismatch")
            s["session"] = {"state": "ready", "session_id": session_id}
            return None, True
        return await self._apply(action)

    async def get_turn(self, operation_id):
        return await self._apply(lambda s: (deepcopy(s.get("turns", {}).get(operation_id)), False))

    async def claim_turn(self, operation_id, session_id, baseline, digest):
        def action(s):
            if s.get("session") != {"state": "ready", "session_id": session_id}: raise ProviderUnavailable("Muse session binding mismatch")
            turns = s.setdefault("turns", {})
            existing = turns.get(operation_id)
            if existing is not None:
                if existing.get("state") != "not_sent": return False, False
                if (existing.get("session_id") != session_id or existing.get("baseline") != baseline
                        or existing.get("digest") != digest):
                    raise ProviderUnavailable("Muse operation correlation mismatch")
                existing["state"] = "in_flight"
                return True, True
            turns[operation_id] = {"session_id": session_id, "baseline": baseline, "digest": digest, "state": "in_flight"}
            return True, True
        return await self._apply(action)

    async def mark_turn_not_sent(self, operation_id, session_id, baseline, digest):
        def action(s):
            turn = s.get("turns", {}).get(operation_id)
            if turn != {"session_id": session_id, "baseline": baseline, "digest": digest, "state": "in_flight"}:
                raise ProviderUnavailable("Muse operation claim mismatch")
            turn["state"] = "not_sent"
            return None, True
        return await self._apply(action)

    async def get_tool(self, operation_id, call_id):
        return await self._apply(lambda s: (deepcopy(s.get("tools", {}).get(operation_id, {}).get(call_id)), False))

    async def claim_tool(self, operation_id, call_id, digest):
        def action(s):
            if operation_id not in s.get("turns", {}): raise ProviderUnavailable("Muse turn is missing")
            calls = s.setdefault("tools", {}).setdefault(operation_id, {})
            if call_id in calls: return False, False
            calls[call_id] = {"digest": digest}
            return True, True
        return await self._apply(action)

    async def finish_tool(self, operation_id, call_id, result: Mapping[str, Any]):
        def action(s):
            tool = s.get("tools", {}).get(operation_id, {}).get(call_id)
            if not tool or "result" in tool: raise ProviderUnavailable("Muse tool claim mismatch")
            tool["result"] = dict(result)
            return None, True
        await self._apply(action)
