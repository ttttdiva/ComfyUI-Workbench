"""Prompt Job依頼者Scopeを合成SQLストアで検証する。"""

import asyncio
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import Boolean, Column, MetaData, String, Table, create_engine
from sqlalchemy.orm import Session

from generation_studio.domain import MembershipRole, ScopeContext, ScopeViolation
from generation_studio.prompt_job_scope import resolve_prompt_job_requester_scope


@pytest.fixture
def store():
    metadata = MetaData()
    def table(name, *columns):
        return Table(name, metadata, *(Column(column, Boolean if column in {"disabled", "archived"} else String) for column in columns))
    jobs = table("llm_prompt_generation_jobs", "id", "workspace_id", "project_id", "principal_id")
    principals = table("principals", "id", "principal_type", "disabled")
    workspaces = table("workspace_memberships", "principal_id", "workspace_id", "role")
    projects = table("projects", "id", "workspace_id", "archived")
    memberships = table("project_memberships", "principal_id", "workspace_id", "project_id", "role")
    engine = create_engine("sqlite:///:memory:")
    metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(jobs.insert(), {"id": "job_1", "workspace_id": "wsp_12345678", "project_id": "prj_12345678", "principal_id": "prn_creator01"})
        conn.execute(principals.insert(), {"id": "prn_creator01", "principal_type": "human", "disabled": False})
        conn.execute(workspaces.insert(), {"principal_id": "prn_creator01", "workspace_id": "wsp_12345678", "role": "editor"})
        conn.execute(projects.insert(), {"id": "prj_12345678", "workspace_id": "wsp_12345678", "archived": False})
        conn.execute(memberships.insert(), {"principal_id": "prn_creator01", "workspace_id": "wsp_12345678", "project_id": "prj_12345678", "role": "editor"})
    class AsyncSessionAdapter:
        def __init__(self):
            self.session = Session(engine)
        async def execute(self, statement):
            return self.session.execute(statement)
    @asynccontextmanager
    async def factory():
        session = AsyncSessionAdapter()
        try:
            yield session
        finally:
            session.session.close()
    yield engine, factory, {"jobs": jobs, "principals": principals, "workspaces": workspaces, "projects": projects, "memberships": memberships}
    engine.dispose()


def worker(**changes):
    values = dict(principal_id="prn_forged01", session_id="ses_12345678", workspace_id="wsp_12345678", project_id="prj_12345678", role=MembershipRole.WORKER)
    values.update(changes)
    return ScopeContext(**values)


def resolve(factory, scope=None, job_id="job_1"):
    return asyncio.run(resolve_prompt_job_requester_scope(job_id, worker_scope=scope or worker(), session_factory=factory))


def test_persisted_creator_and_normal_write_authority(store):
    _, factory, _ = store
    result = resolve(factory)
    assert result.principal_id == "prn_creator01"
    assert result.session_id == "ses_12345678"
    assert result.workspace_id == "wsp_12345678" and result.project_id == "prj_12345678"
    assert result.role is MembershipRole.EDITOR
    result.require_project("prj_12345678")
    assert result.can_write()


@pytest.mark.parametrize("change", [dict(workspace_id="wsp_other123"), dict(project_id="prj_other123"), dict(project_id=None)])
def test_outside_or_unprojected_scope_denied(store, change):
    with pytest.raises(ScopeViolation):
        resolve(store[1], worker(**change))


@pytest.mark.parametrize("target, action, values", [
    ("workspaces", "delete", {}),
    ("memberships", "delete", {}),
    ("principals", "update", {"disabled": True}),
    ("principals", "update", {"principal_type": "other"}),
    ("projects", "update", {"archived": True}),
    ("memberships", "update", {"role": "viewer"}),
    ("memberships", "update", {"role": "worker"}),
    ("memberships", "update", {"role": "invalid"}),
])
def test_membership_and_active_state_denials(store, target, action, values):
    engine, factory, tables = store
    with engine.begin() as conn:
        operation = tables[target].delete() if action == "delete" else tables[target].update().values(**values)
        conn.execute(operation)
    with pytest.raises(ScopeViolation):
        resolve(factory)


def test_service_editor_is_allowed(store):
    engine, factory, tables = store
    with engine.begin() as conn:
        conn.execute(tables["principals"].update().values(principal_type="service"))
    assert resolve(factory).can_write()


def test_missing_job_factory_and_forged_scope_denied(store):
    with pytest.raises(ScopeViolation):
        resolve(store[1], job_id="job_missing")
    with pytest.raises(ScopeViolation):
        resolve(None)
    forged = ScopeContext.model_construct(principal_id="bad", session_id="ses_12345678", workspace_id="wsp_12345678", project_id="prj_12345678", role=MembershipRole.WORKER, policy_version=1)
    with pytest.raises(ScopeViolation):
        resolve(store[1], forged)
