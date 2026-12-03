import asyncio

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from apps.api.material_authoring_tools import create_material, dispatch_material_create, material_create_tool_schema
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore, PromptProgramConflict


def scope(role=MembershipRole.EDITOR):
    return ScopeContext(principal_id="prn_fixture_0001", session_id="ses_fixture_0001",
                        workspace_id="wsp_fixture_0001", project_id="prj_fixture_0001", role=role)


def test_create_replay_and_minimal_result():
    async def run():
        store = InMemoryPromptProgramStore()
        args = {"namespace_path": "fixture/scenery", "role_id": "background",
                "label": "Synthetic scenery", "template_source": "synthetic sky",
                "default_category": "background"}
        first = await create_material(store, scope(), args, idempotency_key="fixture-create-key")
        replay = await create_material(store, scope(), args, idempotency_key="fixture-create-key")
        assert first == replay
        assert set(first) == {"component_id", "revision_id", "state"}
        assert "synthetic sky" not in str(first)
        readback = await store.get_component(scope(), first["component_id"], include_revisions=False)
        assert readback.latest_revision_id == first["revision_id"]
        with pytest.raises(PromptProgramConflict):
            await create_material(store, scope(), {**args, "label": "Changed"}, idempotency_key="fixture-create-key")
        with pytest.raises(HTTPException):
            await create_material(store, scope(MembershipRole.VIEWER), args, idempotency_key="fixture-viewer-key")
        with pytest.raises(ValidationError):
            await create_material(store, scope(), {**args, "owner": "prn_other"}, idempotency_key="fixture-other-key")
    asyncio.run(run())


def test_dispatch_schema_replay_and_conflict(monkeypatch):
    async def requester(job_id, *, worker_scope, session_factory):
        assert job_id == "job_fixture" and session_factory is sentinel
        return scope()

    sentinel = object()
    monkeypatch.setattr("apps.api.material_authoring_tools.resolve_prompt_job_requester_scope", requester)
    schema = material_create_tool_schema()["function"]["parameters"]
    assert schema["additionalProperties"] is False
    assert not {"principal_id", "session_id", "idempotency_key", "permission"} & set(schema["properties"])

    async def run():
        store = InMemoryPromptProgramStore()
        args = {"namespace_path": "fixture/scenery", "component_kind": "selectable", "role_id": "background",
                "label": "Synthetic scenery", "template_source": "synthetic sky", "default_category": "background"}
        first = await dispatch_material_create(store, scope(), sentinel, "job_fixture", 0, args)
        assert first == await dispatch_material_create(store, scope(), sentinel, "job_fixture", 0, args)
        assert first["label"] == args["label"] and first["component_id"] and first["revision_id"]
        with pytest.raises(PromptProgramConflict):
            await dispatch_material_create(store, scope(), sentinel, "job_fixture", 0, {**args, "label": "Changed"})
        with pytest.raises(ValidationError):
            await dispatch_material_create(store, scope(), sentinel, "job_fixture", 0, {**args, "idempotency_key": "forged"})
        with pytest.raises(ValueError):
            await dispatch_material_create(store, scope(), sentinel, "job_fixture", -1, args)
    asyncio.run(run())
