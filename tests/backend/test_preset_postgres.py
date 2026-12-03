"""Durable Preset adapter contract exercised against a transactional DB double.

The production migration is PostgreSQL-only, but the async repository can be
tested here with SQLite's JSON compiler.  The test still covers the important
cross-process properties: stable identity, immutable revisions, scope/ACL,
CAS conflicts, stack order, and fail-closed model conflicts.
"""

from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import CheckConstraint, MetaData
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine

from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.models import Asset, Base, Principal, Project, Workspace
from generation_studio.preset import PresetLayerRevision, PresetModelConflict, PresetRevisionConflict, PresetValidationError
from generation_studio.preset_postgres import PostgresPresetStore


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_preset_double(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


WORKSPACE_ID = "wsp_preset_db01"
PROJECT_ID = "prj_preset_db01"
OWNER_ID = "prn_preset_db01"
VIEWER_ID = "prn_preset_view01"


def _scope(principal_id: str = OWNER_ID, role: MembershipRole = MembershipRole.OWNER) -> ScopeContext:
    return ScopeContext(
        principal_id=principal_id,
        session_id="ses_preset_db01",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=role,
    )


def _metadata() -> MetaData:
    metadata = MetaData()
    names = {"workspaces", "projects", "principals", "assets", "presets", "preset_revisions"}
    for table in Base.metadata.tables.values():
        if table.name in names:
            table.to_metadata(metadata)
    # PostgreSQL JSONB/check expressions are covered by the domain/migration
    # contract.  The SQLite double focuses on transaction/restart behavior.
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def preset_db_double(tmp_path: Path) -> Any:
    database_path = tmp_path / "preset.db"
    engine: AsyncEngine = create_async_engine(f"sqlite+aiosqlite:///{database_path}")
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        session.add_all(
            [
                Workspace(id=WORKSPACE_ID, name="Preset DB double"),
                Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Preset DB double"),
                Principal(id=OWNER_ID, display_name="Preset owner"),
                Principal(id=VIEWER_ID, display_name="Preset viewer"),
                Asset(id="ast_preset_db01", workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, checksum="c" * 64, mime_type="image/png", byte_size=1, storage_key="assets/preset-db01", state="ready", source="upload"),
            ]
        )
        await session.commit()
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_preset_identity_revisions_restart_and_scope_acl(preset_db_double: Any) -> None:
    first = PostgresPresetStore(preset_db_double)
    created = await first.create(
        _scope(),
        {
            "name": "Editorial light",
            "description": "Soft setup",
            "prompt": {"positive": "editorial portrait", "negative": "blurry"},
            "image_settings": {"size_preset_id": "normal_portrait"},
            "generation_settings": {"seed": 17},
            "model_id": "ims_editorial",
        },
    )
    assert created.revision == 1
    restarted = PostgresPresetStore(preset_db_double)
    recovered = await restarted.get(_scope(), created.preset_id)
    assert recovered.revision_id == created.revision_id
    assert recovered.prompt == created.prompt

    appended = await restarted.patch(
        _scope(), created.preset_id, {"generation_settings": {"steps": 28}}, expected_revision=1
    )
    assert appended.revision == 2
    assert (await restarted.get_revision(_scope(), created.preset_id, 1)).revision == 1
    by_id = await restarted.get_revision_by_id(_scope(), created.preset_id, created.revision_id)
    assert by_id.revision == 1
    assert by_id.checksum == created.checksum
    with pytest.raises(PresetRevisionConflict):
        await restarted.patch(_scope(), created.preset_id, {"description": "stale"}, expected_revision=1)

    listed = await restarted.list(_scope())
    assert [item.preset_id for item in listed.items] == [created.preset_id]
    with pytest.raises(Exception):
        await restarted.get(_scope(VIEWER_ID, MembershipRole.VIEWER), created.preset_id)


@pytest.mark.asyncio
async def test_preset_stack_order_and_model_conflict_fail_closed(preset_db_double: Any) -> None:
    store = PostgresPresetStore(preset_db_double)
    first = await store.create(_scope(), {"name": "Base", "prompt": {"positive": "base"}, "model_id": "ims_a"})
    second = await store.create(_scope(), {"name": "Top", "prompt": {"positive": "top"}, "model_id": "ims_b"})
    with pytest.raises(PresetModelConflict):
        await store.resolve_stack(_scope(), [first.preset_id, second.preset_id])


@pytest.mark.asyncio
async def test_preset_stack_returns_immutable_layer_lineage(preset_db_double: Any) -> None:
    store = PostgresPresetStore(preset_db_double)
    first = await store.create(_scope(), {"name": "Base", "prompt": "base"})
    second = await store.create(_scope(), {"name": "Top", "prompt": "top"})
    resolved = await store.resolve_stack(_scope(), [first.preset_id, second.preset_id])
    layers = getattr(resolved, "layer_revisions", ())
    assert all(isinstance(item, PresetLayerRevision) for item in layers)
    assert [item.preset_id for item in layers] == [first.preset_id, second.preset_id]
    assert [item.revision_id for item in layers] == [first.revision_id, second.revision_id]
    assert [item.stack_order for item in layers] == [0, 1]


@pytest.mark.asyncio
async def test_null_prompt_is_normalized_at_durable_not_null_boundary(preset_db_double: Any) -> None:
    store = PostgresPresetStore(preset_db_double)
    created = await store.create(_scope(), {"name": "Nullable prompt", "prompt": None})
    assert created.prompt == ""
    updated = await store.patch(_scope(), created.preset_id, {"prompt": None}, expected_revision=1)
    assert updated.prompt == ""


@pytest.mark.asyncio
async def test_attachment_references_are_scope_checked_at_write(preset_db_double: Any) -> None:
    store = PostgresPresetStore(preset_db_double)
    created = await store.create(_scope(), {"name": "Scoped asset", "attachments": [{"asset_id": "ast_preset_db01", "checksum": "c" * 64}]})
    assert created.attachments[0].asset_id == "ast_preset_db01"
    with pytest.raises(PresetValidationError):
        await store.create(_scope(), {"name": "Guessed asset", "attachments": [{"asset_id": "ast_other001"}]})
