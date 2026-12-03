"""素材棚の投影が本文を読み出さないことを合成データで検証する。"""
import asyncio
from contextlib import asynccontextmanager

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.variation_program_postgres import InMemoryPromptProgramStore, PostgresPromptProgramStore


def test_catalog_projects_only_metadata_and_is_scoped():
    async def run():
        scope = ScopeContext(principal_id="prn_fixture_0001", session_id="ses_fixture_0001", workspace_id="wsp_fixture_0001", project_id="prj_fixture_0001", role=MembershipRole.EDITOR)
        other = scope.model_copy(update={"project_id": "prj_fixture_0002"})
        store = InMemoryPromptProgramStore()
        await store.create_component(scope, {"namespace_path": "fixture/scenery", "component_kind": "selectable", "role_id": "background", "label": "Synthetic", "template_source": "synthetic body", "default_category": "background"}, idempotency_key="catalog-fixture")
        rows = await store.list_component_catalog(scope)
        assert len(rows) == 1
        assert set(rows[0]) == {"component_id", "latest_revision_id", "namespace_path", "component_kind", "role_id", "status", "label"}
        assert rows[0]["label"] == "Synthetic"
        assert await store.list_component_catalog(other) == ()

        class Result:
            def mappings(self): return self
            def all(self): return []
        class Session:
            async def execute(self, statement):
                sql = str(statement).lower()
                assert "template_source" not in sql and "segments" not in sql and "metadata_json" not in sql
                assert "variation_prompt_component_revisions.label" in sql
                assert "workspace_id" in sql and "project_id" in sql
                return Result()
        @asynccontextmanager
        async def sessions():
            yield Session()
        assert await PostgresPromptProgramStore(sessions).list_component_catalog(scope) == ()
    asyncio.run(run())
