from types import SimpleNamespace

import pytest

from generation_studio.domain import ScopeViolation
from generation_studio.repository import PostgresRunRepository


class Session:
    def __init__(self, *rows):
        self.rows = iter(rows)
        self.flushes = 0

    async def scalar(self, statement):
        return next(self.rows)

    async def flush(self):
        self.flushes += 1


@pytest.mark.asyncio
@pytest.mark.parametrize("active", ["wfv_old", None, "wfv_candidate"])
async def test_output_uses_pinned_version_without_changing_active(active):
    definition = SimpleNamespace(id="wfd_1", active_version_id=active)
    version = SimpleNamespace(id="wfv_candidate", definition_id=definition.id)
    session = Session(definition, version)
    scope = SimpleNamespace(workspace_id="wsp_1", project_id="prj_1")
    manifest = SimpleNamespace(executor_kind="comfy", workflow_definition_id=definition.id,
                               workflow_version_id=version.id)

    await PostgresRunRepository(session)._ensure_workflow_refs(scope, manifest)

    assert definition.active_version_id == active
    assert session.flushes == 0


@pytest.mark.asyncio
async def test_output_rejects_version_from_another_definition():
    definition = SimpleNamespace(id="wfd_1", active_version_id="wfv_old")
    version = SimpleNamespace(id="wfv_candidate", definition_id="wfd_other")
    session = Session(definition, version)
    scope = SimpleNamespace(workspace_id="wsp_1", project_id="prj_1")
    manifest = SimpleNamespace(executor_kind="comfy", workflow_definition_id=definition.id,
                               workflow_version_id=version.id)

    with pytest.raises(ScopeViolation):
        await PostgresRunRepository(session)._ensure_workflow_refs(scope, manifest)
