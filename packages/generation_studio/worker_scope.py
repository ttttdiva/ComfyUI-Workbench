"""管理対象worker launcherが使うread-only認可述語とSequence依頼者Scope解決。"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from .domain import MembershipRole, ScopeContext, ScopeViolation
from .models import Principal, Project, ProjectMembership, WorkspaceMembership


async def has_worker_project_membership(
    session: AsyncSession,
    *,
    principal_id: str,
    workspace_id: str,
    project_id: str,
) -> bool:
    """有効なservice workerが、指定された単一project scopeを持つか返す。

    durableな両membership行と有効なservice principalの両方を必須とする。
    launcherのtarget選択用read-only preflightであり、queue claimとrun fenceは
    引き続きそれぞれのproject scopeを独立して検証する。
    """

    statement = (
        select(Principal.id)
        .join(
            WorkspaceMembership,
            WorkspaceMembership.principal_id == Principal.id,
        )
        .join(
            Project,
            and_(
                Project.workspace_id == WorkspaceMembership.workspace_id,
                Project.id == project_id,
            ),
        )
        .join(
            ProjectMembership,
            and_(
                ProjectMembership.principal_id == Principal.id,
                ProjectMembership.workspace_id == Project.workspace_id,
                ProjectMembership.project_id == Project.id,
            ),
        )
        .where(
            Principal.id == principal_id,
            Principal.principal_type == "service",
            Principal.disabled.is_(False),
            WorkspaceMembership.workspace_id == workspace_id,
            WorkspaceMembership.role == MembershipRole.WORKER.value,
            Project.workspace_id == workspace_id,
            Project.archived.is_(False),
            ProjectMembership.workspace_id == workspace_id,
            ProjectMembership.project_id == project_id,
            ProjectMembership.role == MembershipRole.WORKER.value,
        )
        .limit(1)
    )
    return (await session.scalar(statement)) is not None


async def resolve_storyboard_requester_scope(
    sequence_id: str,
    *,
    worker_scope: ScopeContext,
    session_factory: Any,
    sequence_service: Any,
) -> ScopeContext:
    """Sequenceの不変creatorとactive membershipから実依頼者Scopeを解決する。

    親のscheduleが保存したchild ID/operation keyとchildの不変creation receipt/親参照を照合し、
    偽親・失効member・別projectを拒否する。
    """
    if not isinstance(sequence_id, str) or not sequence_id.strip():
        raise ScopeViolation("Sequence ID is invalid")
    if not isinstance(worker_scope, ScopeContext) or not worker_scope.project_id:
        raise ScopeViolation("Worker scope is invalid")

    getter = getattr(sequence_service, "get", None) or getattr(sequence_service, "get_sequence", None)
    if not callable(getter):
        raise ScopeViolation("Sequence service is unavailable")

    seq_res = getter(sequence_id)
    sequence = await seq_res if inspect.isawaitable(seq_res) else seq_res
    if sequence is None:
        raise ScopeViolation(f"Sequence {sequence_id} not found")

    provenance = getattr(sequence, "provenance", {}) or {}
    provenance = provenance if isinstance(provenance, Mapping) else {}
    parent_ref = provenance.get("storyboard_schedule_parent")

    actual_creator_id: str | None = None

    if parent_ref is None:
        # 親Sequence（または通常ユーザー作成Sequence）
        origin = None
        origin_getter = getattr(sequence_service, "get_sequence_origin", None)
        if callable(origin_getter):
            orig_res = origin_getter(sequence_id)
            origin = await orig_res if inspect.isawaitable(orig_res) else orig_res
        if origin is not None:
            if (
                origin.get("workspace_id") != worker_scope.workspace_id
                or origin.get("project_id") != worker_scope.project_id
            ):
                raise ScopeViolation("Sequence aggregate is outside worker project scope")
            actual_creator_id = origin.get("creator_principal_id")
        else:
            raise ScopeViolation("Sequence origin is unavailable")
    else:
        # 子Sequence: 厳格な照合
        if not isinstance(parent_ref, Mapping):
            raise ScopeViolation("Invalid parent reference shape")
        parent_id = parent_ref.get("sequence_id")
        parent_op_key = parent_ref.get("operation_idempotency_key")
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise ScopeViolation("Parent sequence ID is missing")
        if not isinstance(parent_op_key, str) or not parent_op_key.strip():
            raise ScopeViolation("Parent operation key is missing")

        p_res = getter(parent_id)
        parent_seq = await p_res if inspect.isawaitable(p_res) else p_res
        if parent_seq is None:
            raise ScopeViolation(f"Parent sequence {parent_id} not found")

        # 親のserver-owned schedule stateを照合
        parent_prov = getattr(parent_seq, "provenance", {}) or {}
        parent_prov = parent_prov if isinstance(parent_prov, Mapping) else {}
        parent_auto = parent_prov.get("storyboard_automation") or {}
        parent_auto = parent_auto if isinstance(parent_auto, Mapping) else {}
        parent_schedule = parent_auto.get("schedule") or {}
        parent_schedule = parent_schedule if isinstance(parent_schedule, Mapping) else {}

        current_link = not (
            str(parent_schedule.get("child_sequence_id") or "") != sequence_id
            or str(parent_schedule.get("child_operation_idempotency_key") or "") != parent_op_key
        )
        if not current_link:
            history_check = getattr(sequence_service, "has_schedule_child_history", None)
            if not callable(history_check) or not await history_check(parent_id, sequence_id, parent_op_key):
                raise ScopeViolation("Parent schedule reference mismatch")

        # 子の不変creation receiptを照合
        child_origin = None
        origin_getter = getattr(sequence_service, "get_sequence_origin", None)
        if callable(origin_getter):
            c_orig_res = origin_getter(sequence_id)
            child_origin = await c_orig_res if inspect.isawaitable(c_orig_res) else c_orig_res
        if child_origin is not None:
            if (
                child_origin.get("workspace_id") != worker_scope.workspace_id
                or child_origin.get("project_id") != worker_scope.project_id
            ):
                raise ScopeViolation("Child sequence is outside worker project scope")
            receipt = child_origin.get("creation_receipt") or {}
            receipt_op_key = receipt.get("operation_idempotency_key")
            if receipt_op_key != parent_op_key or not receipt.get("request_digest"):
                raise ScopeViolation("Child creation receipt does not match parent schedule operation key")

        else:
            raise ScopeViolation("Child sequence origin is unavailable")

        # 親の不変creatorを取得
        parent_origin = None
        if callable(origin_getter):
            p_orig_res = origin_getter(parent_id)
            parent_origin = await p_orig_res if inspect.isawaitable(p_orig_res) else p_orig_res
        if parent_origin is not None:
            if (
                parent_origin.get("workspace_id") != worker_scope.workspace_id
                or parent_origin.get("project_id") != worker_scope.project_id
            ):
                raise ScopeViolation("Parent sequence is outside worker project scope")
            actual_creator_id = parent_origin.get("creator_principal_id")
        else:
            raise ScopeViolation("Parent sequence origin is unavailable")
        child_creator = child_origin.get("creator_principal_id")
        if child_creator != actual_creator_id:
            if child_creator != worker_scope.principal_id or not callable(session_factory):
                raise ScopeViolation("Child creator is not authorized")
            async with session_factory() as session:
                if not await has_worker_project_membership(session, principal_id=child_creator,
                        workspace_id=worker_scope.workspace_id, project_id=worker_scope.project_id):
                    raise ScopeViolation("Child creator is not an active configured worker")

    if not actual_creator_id:
        raise ScopeViolation("Sequence creator principal could not be resolved")

    # DBセッションからactive project membershipを検証
    if session_factory is not None and callable(session_factory):
        async with session_factory() as session:
            statement = (
                select(ProjectMembership.role)
                .select_from(Principal)
                .join(WorkspaceMembership, WorkspaceMembership.principal_id == Principal.id)
                .join(Project, and_(Project.workspace_id == WorkspaceMembership.workspace_id,
                                    Project.id == worker_scope.project_id))
                .join(ProjectMembership, and_(ProjectMembership.principal_id == Principal.id,
                    ProjectMembership.workspace_id == Project.workspace_id,
                    ProjectMembership.project_id == Project.id))
                .where(Principal.id == actual_creator_id, Principal.disabled.is_(False),
                    WorkspaceMembership.workspace_id == worker_scope.workspace_id,
                    Project.workspace_id == worker_scope.workspace_id, Project.archived.is_(False))
                .limit(1)
            )
            role_val = await session.scalar(statement)
            if role_val is None:
                raise ScopeViolation(
                    f"Sequence creator {actual_creator_id} has no active project membership in {worker_scope.project_id}"
                )
            try:
                role = MembershipRole(role_val)
            except (ValueError, TypeError) as exc:
                raise ScopeViolation("Sequence creator membership role is invalid") from exc
    else:
        raise ScopeViolation("Membership session factory is unavailable")

    res_scope = ScopeContext(
        principal_id=actual_creator_id,
        session_id=worker_scope.session_id,
        workspace_id=worker_scope.workspace_id,
        project_id=worker_scope.project_id,
        role=role,
    )
    if not res_scope.can_write():
        raise ScopeViolation(f"Sequence creator membership {role} does not have write permission")

    return res_scope
