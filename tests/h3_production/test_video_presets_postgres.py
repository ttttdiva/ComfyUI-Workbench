"""H3 Scene/LoRA preset persistence against an isolated PostgreSQL schema."""

from __future__ import annotations

import os
from types import SimpleNamespace
from uuid import uuid4

import pytest
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from generation_studio.domain import MembershipRole, ScopeContext, opaque_id
from generation_studio.h3_lora_presets import (
    H3LoraCatalogService,
    H3LoraCombo,
    H3LoraInventory,
    H3LoraPresetService,
    H3LoraSelection,
)
from generation_studio.h3_production import ProductionDraft
from generation_studio.h3_scene_templates import (
    H3SceneTemplateService,
    SceneTemplateApplyRequest,
    SceneTemplateSaveRequest,
    SceneTemplateScene,
)
from generation_studio.models import Principal, Project, Workspace
from generation_studio.preset import PresetPatch
from generation_studio.preset_postgres import PostgresPresetStore
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine


class _ProfilePins:
    def get(self, _scope: ScopeContext, profile_id: str) -> SimpleNamespace:
        if profile_id != "profile":
            raise ValueError("unknown profile")
        return SimpleNamespace(frame_lengths=(56, 124))


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=opaque_id("prn"),
        session_id=opaque_id("ses"),
        workspace_id=opaque_id("wsp"),
        project_id=opaque_id("prj"),
        role=MembershipRole.OWNER,
    )


async def _migrate(engine: object) -> None:
    async with engine.begin() as connection:  # type: ignore[union-attr]
        def migrate(sync_connection: object) -> None:
            with Operations.context(MigrationContext.configure(sync_connection)):
                revisions = list(
                    ScriptDirectory.from_config(Config("db/migrations/alembic.ini")).walk_revisions()
                )
                for revision in reversed(revisions):
                    revision.module.upgrade()

        await connection.run_sync(migrate)


async def _seed_scope(factory: async_sessionmaker[object], scope: ScopeContext) -> None:
    async with factory() as session, session.begin():
        session.add(Principal(id=scope.principal_id, display_name="Video preset QA"))
        session.add(Workspace(id=scope.workspace_id, name="Video preset QA"))
        await session.flush()
        session.add(Project(id=scope.project_id, workspace_id=scope.workspace_id, name="Video preset QA"))


def _catalog_source() -> dict[str, object]:
    return {
        "schema": "h3-nsfw-lora-notes/v1",
        "loras": [
            {
                "filename_hint": "SyntheticMotion",
                "label": "Synthetic Motion",
                "trigger": "",
                "strength": 0.5,
                "notes": "",
            }
        ],
        "combinations": [],
        "templates": [],
    }


@pytest.mark.asyncio
async def test_h3_video_presets_postgres_roundtrip_revision_restore_and_import() -> None:
    """Scene/LoRA revisions and recommendation pins survive a new store instance."""

    url = os.environ.get("H3_PRODUCTION_TEST_DATABASE_URL")
    if not url:
        pytest.skip("専用CI Postgres URL未設定。実DB保存検証は未実施。")
    pytest.importorskip("asyncpg")

    schema = "video_preset_ci_" + uuid4().hex
    admin = create_async_engine(url)
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    try:
        async with admin.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        await _migrate(engine)

        scope = _scope()
        await _seed_scope(async_sessionmaker(engine, expire_on_commit=False), scope)
        factory = async_sessionmaker(engine, expire_on_commit=False)
        store = PostgresPresetStore(factory)

        production_service = SimpleNamespace(profiles=_ProfilePins())
        scenes = H3SceneTemplateService(store, production_service)
        scene_v1 = await scenes.save(
            scope,
            SceneTemplateSaveRequest(
                name="Quiet opening",
                description="User structured scene",
                scenes=[SceneTemplateScene(title="Opening", prompt="quiet forest", frame_count=124, seed="19")],
                idempotency_key="video-preset-scene-01",
            ),
        )
        raw_scene_v1 = await store.get(scope, scene_v1.preset_id)
        assert scene_v1.revision == 1

        scene_v2 = await scenes.save(
            scope,
            SceneTemplateSaveRequest(
                name="Quiet opening",
                description="User structured scene revised",
                preset_id=scene_v1.preset_id,
                expected_revision=1,
                scenes=[SceneTemplateScene(title="Opening", prompt="quiet forest at dawn", frame_count=124, seed="20")],
                idempotency_key="video-preset-scene-02",
            ),
        )
        assert scene_v2.revision == 2
        assert scene_v2.revision_id != scene_v1.revision_id

        fresh_store = PostgresPresetStore(factory)
        fresh_scenes = H3SceneTemplateService(fresh_store, production_service)
        restored_scene = await fresh_scenes.get(scope, scene_v1.preset_id)
        old_scene = await fresh_store.get_revision(scope, scene_v1.preset_id, 1)
        latest_scene = await fresh_store.get(scope, scene_v1.preset_id)
        assert restored_scene.revision == 2
        assert old_scene.revision == 1
        assert old_scene.checksum == raw_scene_v1.checksum
        assert latest_scene.checksum != old_scene.checksum

        applied = await fresh_scenes.apply(
            scope,
            scene_v1.preset_id,
            SceneTemplateApplyRequest(
                draft=ProductionDraft.model_validate(
                    {
                        "title": "Current production",
                        "brief": "keep current authoring context",
                        "profile_id": "profile",
                        "scenes": [
                            {
                                "scene_id": "shot_current01",
                                "title": "Current",
                                "prompt": "current prompt",
                                "frame_count": 124,
                                "seed": "7",
                                "references": [
                                    {
                                        "reference_id": "h3ref_" + "a" * 32,
                                        "revision": 1,
                                        "strength": 1,
                                    }
                                ],
                            }
                        ],
                    }
                )
            ),
        )
        assert applied.template.revision == 2
        assert applied.draft.scenes[0].scene_id != "shot_current01"
        assert applied.draft.scenes[0].references == []
        assert applied.draft.scenes[0].prompt == "quiet forest at dawn"

        adapter_id = "wad_h3_video_pg0001"
        inventory = H3LoraInventory(
            frozenset({adapter_id}),
            labels={adapter_id: ("SyntheticMotion.safetensors",)},
        )
        lora = H3LoraPresetService(fresh_store, lambda: inventory)
        lora_v1 = await lora.save(
            scope,
            H3LoraCombo(
                name="User motion recipe",
                description="User-owned recipe",
                loras=(H3LoraSelection(adapter_id=adapter_id, strength=0.65),),
            ),
        )
        assert lora_v1.revision == 1
        lora_revision_1 = await fresh_store.get_revision(scope, lora_v1.preset_id, 1)

        lora_v2 = await fresh_store.patch(
            scope,
            lora_v1.preset_id,
            PresetPatch(description="User-owned recipe revised"),
            expected_revision=1,
        )
        assert lora_v2.revision == 2
        assert lora_v2.checksum != lora_revision_1.checksum

        restarted_store = PostgresPresetStore(factory)
        restarted_lora = H3LoraPresetService(restarted_store, lambda: inventory)
        restored_lora = await restarted_lora.get(scope, lora_v1.preset_id)
        applied_lora = await restarted_lora.apply(scope, lora_v1.preset_id)
        old_lora = await restarted_store.get_revision(scope, lora_v1.preset_id, 1)
        assert restored_lora.revision == 2
        assert applied_lora.revision == 2
        assert restored_lora.checksum == applied_lora.checksum == lora_v2.checksum
        assert old_lora.checksum == lora_revision_1.checksum
        assert restored_lora.loras == lora_v1.loras

        catalog = H3LoraCatalogService(
            restarted_store,
            lambda: inventory,
            source_loader=_catalog_source,
        )
        candidates = await catalog.candidates()
        candidate = next(item for item in candidates.loras if item.status == "available")
        imported = await catalog.import_recommendation(scope, candidate.candidate_id)
        imported_revision = await restarted_store.get_revision(scope, imported["preset_id"], 1)
        restarted_again = PostgresPresetStore(factory)
        imported_restored = await restarted_again.get_revision(scope, imported["preset_id"], 1)
        assert imported["revision_id"] == imported_revision.revision_id
        assert imported["checksum"] == imported_revision.checksum
        assert imported_restored.revision_id == imported_revision.revision_id
        assert imported_restored.checksum == imported_revision.checksum
        assert imported_restored.metadata["catalog_recommendations"][0]["resource_id"] == adapter_id

        empty_catalog = H3LoraCatalogService(
            restarted_again,
            lambda: inventory,
            source_loader=lambda: {
                "schema": "h3-nsfw-lora-notes/v1",
                "loras": [],
                "combinations": [],
                "templates": [],
            },
        )
        empty = await empty_catalog.candidates()
        assert empty.available is False and empty.reason == "source_empty"
    finally:
        await engine.dispose()
        async with admin.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        await admin.dispose()
