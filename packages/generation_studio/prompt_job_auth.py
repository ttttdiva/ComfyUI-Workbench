"""Trusted requester AuthSession context recovery for PromptGenerationJobs.

Persists and recovers the trusted requester's AuthSession reference across the
S2S boundary between API job creation and background worker/provider execution.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
import inspect
from typing import Any

from sqlalchemy import select

from generation_studio.auth_lifecycle import ScopeDenied, ScopeMembership
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.models import (
    Principal,
    PromptGenerationJobRecord,
    RefreshTokenFamily,
    Session as SessionRecord,
)


def _utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class PromptJobAuthContext:
    """Internal metadata and recovered AuthSession context for a PromptGenerationJob."""

    job_id: str
    principal_id: str
    session_id: str | None
    workspace_id: str
    project_id: str | None
    is_valid: bool
    status: str
    consumer_available: bool = False
    scope: ScopeContext | None = None
    reason: str | None = None

    def require_consumer_scope(self) -> ScopeContext:
        """Return the trusted requester ScopeContext or fail if unavailable for consumer use."""
        if not self.is_valid or not self.consumer_available or self.scope is None:
            raise ScopeDenied(self.reason or f"requester auth session is unavailable: {self.status}")
        return self.scope

    def require_valid(self) -> None:
        """Assert that the job auth context is valid (either standalone or consumer-ready)."""
        if not self.is_valid:
            raise ScopeDenied(self.reason or f"job auth context is invalid: {self.status}")


class PromptJobAuthResolver:
    """Metadata-only resolver that recovers trusted requester AuthSession context."""

    def __init__(
        self,
        session_factory: Any,
        *,
        clock: Callable[[], datetime] | None = None,
        membership_resolver: Callable[..., Any] | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.membership_resolver = membership_resolver

    async def _resolve_membership(
        self,
        session: Any,
        principal_id: str,
        workspace_id: str,
        project_id: str | None,
    ) -> ScopeMembership:
        if self.membership_resolver is not None:
            resolved = self.membership_resolver(principal_id, workspace_id, project_id)
            if inspect.isawaitable(resolved):
                resolved = await resolved
            if resolved is None:
                raise ScopeDenied("membership is missing")
            return ScopeMembership.from_value(
                resolved,
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
            )
        from generation_studio.models import WorkspaceMembership, Project, ProjectMembership
        try:
            ws_membership = await session.scalar(
                select(WorkspaceMembership).where(
                    WorkspaceMembership.principal_id == principal_id,
                    WorkspaceMembership.workspace_id == workspace_id,
                )
            )
            if ws_membership is None:
                raise ScopeDenied("workspace membership is missing")
            role = ws_membership.role
            if project_id is not None:
                project_row = await session.scalar(
                    select(Project).where(
                        Project.id == project_id,
                        Project.workspace_id == workspace_id,
                        Project.archived.is_(False),
                    )
                )
                if project_row is None:
                    raise ScopeDenied("project is missing or archived")
                project_membership = await session.scalar(
                    select(ProjectMembership).where(
                        ProjectMembership.principal_id == principal_id,
                        ProjectMembership.workspace_id == workspace_id,
                        ProjectMembership.project_id == project_id,
                    )
                )
                if project_membership is None:
                    raise ScopeDenied("project membership is missing")
                role = project_membership.role
            return ScopeMembership(
                principal_id=principal_id,
                workspace_id=workspace_id,
                project_id=project_id,
                role=MembershipRole(role),
                policy_version=int(ws_membership.policy_version),
            )
        except ScopeDenied:
            raise
        except Exception:
            raise ScopeDenied("workspace membership lookup failed")

    async def resolve_job_auth(
        self,
        job_id: str,
        *,
        workspace_id: str | None = None,
        project_id: str | None = None,
        worker_scope: ScopeContext | None = None,
    ) -> PromptJobAuthContext:
        """Recover requester AuthSession context using metadata-only queries.

        Never queries or parses request_json. Worker session ID is never caller identity.
        """
        if worker_scope is not None:
            # Worker session ID is NOT caller identity; no WORKER-format authority exception.
            if workspace_id is not None and worker_scope.workspace_id != workspace_id:
                raise ScopeDenied("worker scope workspace mismatch")
            if project_id is not None and worker_scope.project_id != project_id:
                raise ScopeDenied("worker scope project mismatch")
            # The worker context bounds the metadata lookup itself. Optional
            # explicit filters must never make an omitted scope unrestricted.
            workspace_id = worker_scope.workspace_id
            project_id = worker_scope.project_id

        async with self.session_factory() as session:
            stmt = select(
                PromptGenerationJobRecord.id,
                PromptGenerationJobRecord.principal_id,
                PromptGenerationJobRecord.session_id,
                PromptGenerationJobRecord.workspace_id,
                PromptGenerationJobRecord.project_id,
            ).where(PromptGenerationJobRecord.id == job_id)
            if workspace_id is not None:
                stmt = stmt.where(PromptGenerationJobRecord.workspace_id == workspace_id)
            if project_id is not None:
                stmt = stmt.where(PromptGenerationJobRecord.project_id == project_id)
            elif worker_scope is not None:
                stmt = stmt.where(PromptGenerationJobRecord.project_id.is_(None))

            result = (await session.execute(stmt)).first()
            if result is None:
                raise KeyError(f"prompt generation job {job_id} not found")

            j_id, principal_id, session_id, w_id, p_id = (
                result[0],
                result[1],
                result[2],
                result[3],
                result[4],
            )

            # Check if session is missing (legacy or standalone job)
            if session_id is None:
                return PromptJobAuthContext(
                    job_id=j_id,
                    principal_id=principal_id,
                    session_id=None,
                    workspace_id=w_id,
                    project_id=p_id,
                    is_valid=True,
                    status="unavailable_missing_session",
                    consumer_available=False,
                    scope=None,
                    reason="requester auth session is unavailable: legacy or standalone job without auth session reference",
                )

            return await self._validate_session_and_membership(
                session,
                job_id=j_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=w_id,
                project_id=p_id,
            )
    async def resolve_scope_auth(self, scope: ScopeContext) -> PromptJobAuthContext:
        """Validate a trusted ScopeContext directly using metadata-only queries.

        Never queries or parses request_json. Does not create a fake job.
        """
        if not scope.session_id:
            return PromptJobAuthContext(
                job_id="",
                principal_id=scope.principal_id,
                session_id=None,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
                is_valid=True,
                status="unavailable_missing_session",
                consumer_available=False,
                scope=None,
                reason="requester auth session is unavailable: legacy or standalone job without auth session reference",
            )
        async with self.session_factory() as session:
            return await self._validate_session_and_membership(
                session,
                job_id="",
                principal_id=scope.principal_id,
                session_id=scope.session_id,
                workspace_id=scope.workspace_id,
                project_id=scope.project_id,
            )

    async def _validate_session_and_membership(
        self,
        session: Any,
        *,
        job_id: str,
        principal_id: str,
        session_id: str,
        workspace_id: str,
        project_id: str | None,
    ) -> PromptJobAuthContext:
        # Query Session row
        session_row = (await session.execute(
            select(SessionRecord.id, SessionRecord.principal_id, SessionRecord.refresh_family_id,
                   SessionRecord.revoked_at, SessionRecord.refresh_expires_at,
                   SessionRecord.expires_at, SessionRecord.policy_version)
            .where(SessionRecord.id == session_id)
        )).first()
        if session_row is None:
            return PromptJobAuthContext(
                job_id=job_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=workspace_id,
                project_id=project_id,
                is_valid=False,
                status="session_not_found",
                consumer_available=False,
                reason="persisted auth session not found",
            )

        # Principal match (wrong owner check)
        if session_row.principal_id != principal_id:
            return PromptJobAuthContext(
                job_id=job_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=workspace_id,
                project_id=project_id,
                is_valid=False,
                status="wrong_owner",
                consumer_available=False,
                reason="session owner does not match job principal",
            )

        # Principal active check
        principal_row = (await session.execute(
            select(Principal.disabled).where(Principal.id == principal_id)
        )).first()
        if principal_row is None or bool(principal_row.disabled):
            return PromptJobAuthContext(
                job_id=job_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=workspace_id,
                project_id=project_id,
                is_valid=False,
                status="principal_disabled",
                consumer_available=False,
                reason="job principal is disabled or missing",
            )

        # Revocation check on session
        if session_row.revoked_at is not None:
            return PromptJobAuthContext(
                job_id=job_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=workspace_id,
                project_id=project_id,
                is_valid=False,
                status="session_revoked",
                consumer_available=False,
                reason="persisted auth session is revoked",
            )

        # Revocation check on refresh family
        if session_row.refresh_family_id:
            family = (await session.execute(
                select(RefreshTokenFamily.revoked_at).where(
                    RefreshTokenFamily.id == session_row.refresh_family_id
                )
            )).first()
            if family is not None and family.revoked_at is not None:
                return PromptJobAuthContext(
                    job_id=job_id,
                    principal_id=principal_id,
                    session_id=session_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    is_valid=False,
                    status="session_revoked",
                    consumer_available=False,
                    reason="session refresh family is revoked",
                )

        # Expiry check
        now = _utc(self.clock())
        refresh_expires_at = getattr(session_row, "refresh_expires_at", None) or getattr(
            session_row, "expires_at", None
        )
        if refresh_expires_at is not None and _utc(refresh_expires_at) <= now:
            return PromptJobAuthContext(
                job_id=job_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=workspace_id,
                project_id=project_id,
                is_valid=False,
                status="session_expired",
                consumer_available=False,
                reason="persisted auth session has expired",
            )

        # Membership recheck
        try:
            membership = await self._resolve_membership(
                session, principal_id, workspace_id, project_id
            )
            if membership.policy_version < int(session_row.policy_version):
                return PromptJobAuthContext(
                    job_id=job_id,
                    principal_id=principal_id,
                    session_id=session_id,
                    workspace_id=workspace_id,
                    project_id=project_id,
                    is_valid=False,
                    status="policy_version_stale",
                    consumer_available=False,
                    reason="membership policy version is stale",
                )
        except Exception as exc:
            return PromptJobAuthContext(
                job_id=job_id,
                principal_id=principal_id,
                session_id=session_id,
                workspace_id=workspace_id,
                project_id=project_id,
                is_valid=False,
                status="membership_denied",
                consumer_available=False,
                reason=str(exc),
            )

        scope = ScopeContext(
            principal_id=principal_id,
            session_id=session_row.id,
            workspace_id=workspace_id,
            project_id=project_id,
            role=membership.role,
            policy_version=membership.policy_version,
        )
        return PromptJobAuthContext(
            job_id=job_id,
            principal_id=principal_id,
            session_id=session_row.id,
            workspace_id=workspace_id,
            project_id=project_id,
            is_valid=True,
            status="valid",
            consumer_available=True,
            scope=scope,
        )


__all__ = [
    "PromptJobAuthContext",
    "PromptJobAuthResolver",
]
