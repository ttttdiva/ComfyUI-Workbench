from __future__ import annotations

import pytest

from generation_studio.auth_lifecycle import ScopeDenied
from generation_studio.auth_postgres import AuthPostgresRepository, MembershipNotFound
from generation_studio.domain import MembershipRole, opaque_id
from generation_studio.models import Project, ProjectMembership, WorkspaceMembership
from generation_studio.security import TokenService


PRINCIPAL = opaque_id("prn")
WORKSPACE = opaque_id("wsp")
PROJECT = opaque_id("prj")


class _ScalarRows:
    def __init__(self, rows: list[object]) -> None:
        self.rows = rows

    def all(self) -> list[object]:
        return list(self.rows)


class _MembershipSession:
    def __init__(self, workspaces: list[WorkspaceMembership], projects: list[ProjectMembership], catalog: list[Project]) -> None:
        self.workspaces = workspaces
        self.projects = projects
        self.catalog = catalog

    async def scalars(self, statement: object) -> _ScalarRows:
        entity = getattr(statement, "column_descriptions", [{}])[0].get("type")
        if entity is WorkspaceMembership:
            return _ScalarRows(self.workspaces)
        if entity is ProjectMembership:
            return _ScalarRows(self.projects)
        if entity is Project:
            return _ScalarRows([row for row in self.catalog if not row.archived])
        raise AssertionError(f"unexpected query entity: {entity!r}")


def _repo(session: object) -> AuthPostgresRepository:
    return AuthPostgresRepository(session, TokenService(pepper="default-scope-test-pepper"))


@pytest.mark.asyncio
async def test_default_scope_resolves_one_workspace_level_membership() -> None:
    session = _MembershipSession(
        [WorkspaceMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, role=MembershipRole.OWNER, policy_version=2)],
        [],
        [],
    )
    scope = await _repo(session).resolve_default_scope(PRINCIPAL)
    assert scope.workspace_id == WORKSPACE and scope.project_id is None


@pytest.mark.asyncio
async def test_default_scope_resolves_one_active_project_membership() -> None:
    session = _MembershipSession(
        [WorkspaceMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, role=MembershipRole.OWNER, policy_version=2)],
        [ProjectMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=PROJECT, role=MembershipRole.EDITOR)],
        [Project(id=PROJECT, workspace_id=WORKSPACE, name="default", archived=False)],
    )
    scope = await _repo(session).resolve_default_scope(PRINCIPAL)
    assert scope.workspace_id == WORKSPACE and scope.project_id == PROJECT


@pytest.mark.asyncio
async def test_default_scope_rejects_missing_ambiguous_and_archived_memberships() -> None:
    with pytest.raises(MembershipNotFound):
        await _repo(_MembershipSession([], [], [])).resolve_default_scope(PRINCIPAL)

    second = opaque_id("prj")
    ambiguous = _MembershipSession(
        [WorkspaceMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, role=MembershipRole.OWNER, policy_version=1)],
        [
            ProjectMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=PROJECT, role=MembershipRole.EDITOR),
            ProjectMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=second, role=MembershipRole.EDITOR),
        ],
        [Project(id=PROJECT, workspace_id=WORKSPACE, name="one", archived=False), Project(id=second, workspace_id=WORKSPACE, name="two", archived=False)],
    )
    with pytest.raises(ScopeDenied):
        await _repo(ambiguous).resolve_default_scope(PRINCIPAL)

    archived = _MembershipSession(
        [WorkspaceMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, role=MembershipRole.OWNER, policy_version=1)],
        [ProjectMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, project_id=PROJECT, role=MembershipRole.EDITOR)],
        [Project(id=PROJECT, workspace_id=WORKSPACE, name="archived", archived=True)],
    )
    with pytest.raises(ScopeDenied):
        await _repo(archived).resolve_default_scope(PRINCIPAL)


@pytest.mark.asyncio
async def test_default_scope_callback_must_be_exact_and_membership_is_rechecked() -> None:
    callback_repo = AuthPostgresRepository(
        object(),
        TokenService(pepper="default-scope-callback-pepper"),
        default_scope_resolver=lambda _principal: {"workspace_id": WORKSPACE, "project_id": PROJECT},
        membership_resolver=lambda _principal, workspace, project: {
            "principal_id": PRINCIPAL,
            "workspace_id": workspace,
            "project_id": project,
            "role": MembershipRole.OWNER,
            "policy_version": 1,
        },
    )
    scope = await callback_repo.resolve_default_scope(PRINCIPAL)
    assert scope.project_id == PROJECT

    ambiguous = AuthPostgresRepository(
        object(), TokenService(pepper="default-scope-ambiguous-pepper"), default_scope_resolver=lambda _principal: [
            {"workspace_id": WORKSPACE, "project_id": PROJECT},
            {"workspace_id": WORKSPACE, "project_id": opaque_id("prj")},
        ]
    )
    with pytest.raises(ScopeDenied):
        await ambiguous.resolve_default_scope(PRINCIPAL)
