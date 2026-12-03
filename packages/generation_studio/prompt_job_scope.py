"""永続化されたPrompt Jobの作成者から書き込みScopeを解決する。"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError
from sqlalchemy import and_, select

from .domain import MembershipRole, ScopeContext, ScopeViolation
from .models import Principal, Project, ProjectMembership, PromptGenerationJobRecord, WorkspaceMembership


async def resolve_prompt_job_requester_scope(
    job_id: str, *, worker_scope: ScopeContext, session_factory: Any
) -> ScopeContext:
    """保存済み作成者と現在のmembershipだけを認可の根拠とする。"""
    if not isinstance(job_id, str) or not job_id.strip():
        raise ScopeViolation("Prompt job ID is invalid")
    if not isinstance(worker_scope, ScopeContext):
        raise ScopeViolation("Worker scope is invalid")
    try:
        scope = ScopeContext.model_validate(worker_scope.model_dump())
    except (ValidationError, ValueError, TypeError) as exc:
        raise ScopeViolation("Worker scope is invalid") from exc
    if not scope.project_id or not callable(session_factory):
        raise ScopeViolation("Project scope or membership session factory is unavailable")

    statement = (
        select(PromptGenerationJobRecord.id, PromptGenerationJobRecord.workspace_id,
               PromptGenerationJobRecord.project_id, PromptGenerationJobRecord.principal_id,
               ProjectMembership.role)
        .select_from(PromptGenerationJobRecord)
        .join(Principal, Principal.id == PromptGenerationJobRecord.principal_id)
        .join(WorkspaceMembership, and_(
            WorkspaceMembership.principal_id == Principal.id,
            WorkspaceMembership.workspace_id == PromptGenerationJobRecord.workspace_id,
        ))
        .join(Project, and_(Project.workspace_id == PromptGenerationJobRecord.workspace_id,
                            Project.id == PromptGenerationJobRecord.project_id))
        .join(ProjectMembership, and_(ProjectMembership.principal_id == Principal.id,
                                      ProjectMembership.workspace_id == Project.workspace_id,
                                      ProjectMembership.project_id == Project.id))
        .where(PromptGenerationJobRecord.id == job_id,
               PromptGenerationJobRecord.workspace_id == scope.workspace_id,
               PromptGenerationJobRecord.project_id == scope.project_id,
               Principal.principal_type.in_(("human", "service")),
               Principal.disabled.is_(False), Project.archived.is_(False))
        .limit(1)
    )
    async with session_factory() as session:
        row = (await session.execute(statement)).first()
    if row is None:
        raise ScopeViolation("Prompt job or active creator membership is unavailable")
    try:
        role = MembershipRole(row.role)
        requester = ScopeContext(principal_id=row.principal_id, session_id=scope.session_id,
                                 workspace_id=row.workspace_id, project_id=row.project_id, role=role)
    except (ValueError, TypeError, ValidationError) as exc:
        raise ScopeViolation("Prompt job creator scope is invalid") from exc
    requester.require_project(scope.project_id)
    if not requester.can_write():
        raise ScopeViolation("Prompt job creator cannot write")
    return requester
