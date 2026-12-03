from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from generation_studio.models import (
    Base,
    Principal,
    Project,
    VariationPromptProgramRecord,
    VariationPromptProgramRevisionRecord,
    VariationPromptSchemaRecord,
    Workspace,
)
from generation_studio.variation_program_provisioning import (
    DEFAULT_PROMPT_SCHEMA_ID,
    DEFAULT_PROMPT_SCHEMA_REVISION_ID,
    DIRECT_COMPOSE_PROGRAM_ID,
    DIRECT_COMPOSE_PROGRAM_REVISION_ID,
    BuiltinProvisioningError,
    provision_builtin_prompt_programs,
    scoped_builtin_prompt_ids,
)
from sqlalchemy import CheckConstraint, MetaData, select
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_provisioning_double(
    _type: Any, _compiler: Any, **_kw: Any
) -> str:
    return "JSON"


WORKSPACE_ID = "wsp_provision01"
PROJECT_ID = "prj_provision01"
PROJECT_ID_2 = "prj_provision02"
PRINCIPAL_ID = "prn_provision01"
PRINCIPAL_ID_2 = "prn_provision02"


def _metadata() -> MetaData:
    metadata = MetaData()
    names = {
        "workspaces",
        "projects",
        "principals",
        "variation_prompt_components",
        "variation_prompt_component_revisions",
        "variation_prompt_programs",
        "variation_prompt_program_revisions",
        "variation_prompt_schemas",
        "variation_prompt_schema_revisions",
        "presets",
        "preset_revisions",
    }
    for table in Base.metadata.tables.values():
        if table.name in names:
            table.to_metadata(metadata)
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def provisioning_db(tmp_path: Path) -> Any:
    engine: AsyncEngine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'provisioning.db'}"
    )
    metadata = _metadata()
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
        autoflush=False,
    )
    async with factory() as session:
        session.add_all(
            [
                Workspace(
                    id=WORKSPACE_ID,
                    name="Provisioning workspace",
                ),
                Project(
                    id=PROJECT_ID,
                    workspace_id=WORKSPACE_ID,
                    name="Provisioning project one",
                ),
                Project(
                    id=PROJECT_ID_2,
                    workspace_id=WORKSPACE_ID,
                    name="Provisioning project two",
                ),
                Principal(
                    id=PRINCIPAL_ID,
                    display_name="Provisioning worker one",
                ),
                Principal(
                    id=PRINCIPAL_ID_2,
                    display_name="Provisioning worker two",
                ),
            ]
        )
        await session.commit()
    try:
        yield factory
    finally:
        await engine.dispose()


def test_scoped_builtin_ids_are_stable_and_project_distinct() -> None:
    first = scoped_builtin_prompt_ids(WORKSPACE_ID, PROJECT_ID)
    replay = scoped_builtin_prompt_ids(WORKSPACE_ID, PROJECT_ID)
    second = scoped_builtin_prompt_ids(WORKSPACE_ID, PROJECT_ID_2)

    assert first == replay
    assert first["program_id"] != second["program_id"]
    assert first["program_revision_id"] != second["program_revision_id"]
    assert first["schema_id"] != second["schema_id"]
    assert first["schema_revision_id"] != second["schema_revision_id"]
    assert all(len(value) <= 64 for value in first.values())
    assert all(len(value) <= 64 for value in second.values())


@pytest.mark.asyncio
async def test_builtin_provisioning_is_idempotent(
    provisioning_db: Any,
) -> None:
    first = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
    )
    second = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
    )

    assert first["created"] == 2
    assert second["noop"] is True
    assert first["program"]["id"] == second["program"]["id"]
    assert first["schema"]["id"] == second["schema"]["id"]


@pytest.mark.asyncio
async def test_two_projects_receive_independent_builtin_rows(
    provisioning_db: Any,
) -> None:
    first = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
    )
    second = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID_2,
        principal_id=PRINCIPAL_ID_2,
    )

    assert first["program"]["id"] != second["program"]["id"]
    assert first["schema"]["id"] != second["schema"]["id"]

    async with provisioning_db() as session:
        programs = (
            await session.scalars(
                select(VariationPromptProgramRecord)
            )
        ).all()
        schemas = (
            await session.scalars(
                select(VariationPromptSchemaRecord)
            )
        ).all()

    assert {
        (row.workspace_id, row.project_id, row.id)
        for row in programs
    } == {
        (WORKSPACE_ID, PROJECT_ID, first["program"]["id"]),
        (WORKSPACE_ID, PROJECT_ID_2, second["program"]["id"]),
        (WORKSPACE_ID, PROJECT_ID, first["scene_program"]["id"]),
        (WORKSPACE_ID, PROJECT_ID_2, second["scene_program"]["id"]),
        (WORKSPACE_ID, PROJECT_ID, first["scene_set_program"]["id"]),
        (WORKSPACE_ID, PROJECT_ID_2, second["scene_set_program"]["id"]),
    }
    assert first["scene_set_program"]["id"].startswith("vpg_character_scene_set_")
    assert first["scene_set_program"]["id"] != first["scene_program"]["id"]
    assert second["scene_set_program"]["id"] != first["scene_set_program"]["id"]
    assert {
        (row.workspace_id, row.project_id, row.id)
        for row in schemas
    } == {
        (WORKSPACE_ID, PROJECT_ID, first["schema"]["id"]),
        (WORKSPACE_ID, PROJECT_ID_2, second["schema"]["id"]),
    }


@pytest.mark.asyncio
async def test_existing_legacy_ids_remain_compatible(
    provisioning_db: Any,
) -> None:
    legacy = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
        program_id=DIRECT_COMPOSE_PROGRAM_ID,
        program_revision_id=DIRECT_COMPOSE_PROGRAM_REVISION_ID,
        schema_id=DEFAULT_PROMPT_SCHEMA_ID,
        schema_revision_id=DEFAULT_PROMPT_SCHEMA_REVISION_ID,
    )
    replay = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
    )

    assert replay["noop"] is True
    assert replay["program"]["id"] == DIRECT_COMPOSE_PROGRAM_ID
    assert (
        replay["program"]["revision_id"]
        == DIRECT_COMPOSE_PROGRAM_REVISION_ID
    )
    assert replay["schema"]["id"] == DEFAULT_PROMPT_SCHEMA_ID
    assert (
        replay["schema"]["revision_id"]
        == DEFAULT_PROMPT_SCHEMA_REVISION_ID
    )

    # A second project must not collide with the retained legacy PK.
    second = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID_2,
        principal_id=PRINCIPAL_ID_2,
    )
    assert second["program"]["id"] != legacy["program"]["id"]
    assert second["schema"]["id"] != legacy["schema"]["id"]


@pytest.mark.asyncio
async def test_builtin_provisioning_fails_closed_on_canonical_divergence(
    provisioning_db: Any,
) -> None:
    result = await provision_builtin_prompt_programs(
        provisioning_db,
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        principal_id=PRINCIPAL_ID,
    )

    async with provisioning_db() as session:
        row = await session.scalar(
            select(VariationPromptProgramRevisionRecord).where(
                VariationPromptProgramRevisionRecord.id
                == result["program"]["revision_id"]
            )
        )
        assert row is not None
        row.definition_json = {"tampered": True}
        await session.commit()

    with pytest.raises(BuiltinProvisioningError):
        await provision_builtin_prompt_programs(
            provisioning_db,
            workspace_id=WORKSPACE_ID,
            project_id=PROJECT_ID,
            principal_id=PRINCIPAL_ID,
        )


@pytest.mark.asyncio
@pytest.mark.skipif(
    not bool(__import__("os").environ.get("GENERATION_STUDIO_TEST_DATABASE_URL")),
    reason="dedicated PostgreSQL URL not configured",
)
async def test_postgres_concurrent_builtin_provisioning_is_singleton() -> None:
    """Run against the dedicated migrated PostgreSQL test database.

    The fixture/bootstrap job must create the scope/principal before this test.
    This verifies the pg_advisory_xact_lock path rather than SQLite behavior.
    """

    import os

    url = os.environ["GENERATION_STUDIO_TEST_DATABASE_URL"]
    engine = create_async_engine(url)
    factory = async_sessionmaker(
        engine,
        expire_on_commit=False,
        autoflush=False,
    )
    try:
        results = await asyncio.gather(
            *(
                provision_builtin_prompt_programs(
                    factory,
                    workspace_id=WORKSPACE_ID,
                    project_id=PROJECT_ID,
                    principal_id=PRINCIPAL_ID,
                )
                for _ in range(8)
            )
        )
        assert len(
            {item["program"]["id"] for item in results}
        ) == 1
        assert len(
            {item["schema"]["id"] for item in results}
        ) == 1
        assert sum(item["created"] for item in results) in {0, 2}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_starter_library_is_complete_idempotent_and_preserves_user_changes(provisioning_db: Any) -> None:
    from generation_studio.models import (
        VariationPromptComponentRecord,
        VariationPromptComponentRevisionRecord,
    )
    from generation_studio.variation_starter_library import (
        legacy_starter_components,
        starter_components,
    )

    expected = starter_components()
    legacy = legacy_starter_components()
    first = await provision_builtin_prompt_programs(provisioning_db, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_ID)
    namespaces = [item["namespace_path"] for item in expected]
    legacy_namespaces = {item["namespace_path"] for item in legacy}
    assert len(legacy) == 132
    assert legacy_namespaces <= set(namespaces)
    assert len(set(namespaces)) == len(namespaces)
    assert first["components_created"] == len(expected)
    poses = [item for item in expected if item.get("role_id") == "pose"]
    assert {item["metadata"]["party_size"] for item in poses} >= {1, 2, 3}
    json_dir = Path(__file__).resolve().parents[2] / "packages" / "generation_studio" / "data" / "prompt_library"
    json_files = [path for path in json_dir.glob("*.json") if path.name not in {"catalog.json", "presets.json", "scene_sets.json"}] if json_dir.is_dir() else []
    if json_files:
        assert len(expected) > 132
        assert any(item["namespace_path"] not in legacy_namespaces for item in expected)
    async with provisioning_db() as session:
        rows = (await session.scalars(select(VariationPromptComponentRecord))).all()
        assert len(rows) == len(expected)
        row = rows[0]
        pinned_id = row.latest_revision_id
        row.status = "archived"
        revision = await session.get(VariationPromptComponentRevisionRecord, pinned_id)
        revision.label = "User-customized label"
        await session.commit()
    replay = await provision_builtin_prompt_programs(provisioning_db, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_ID)
    assert replay["components_created"] == 0
    assert replay["presets_created"] == 0
    assert replay["scene_set_program"]["created"] is False
    assert replay["noop"] is True
    async with provisioning_db() as session:
        row = await session.get(VariationPromptComponentRecord, row.id)
        assert row.status == "archived"
        assert row.latest_revision_id == pinned_id
        revision = await session.get(VariationPromptComponentRevisionRecord, pinned_id)
        assert revision.label == "User-customized label"
        assert len((await session.scalars(select(VariationPromptComponentRecord))).all()) == len(expected)


def test_starter_templates_are_valid_independent_inputs() -> None:
    from generation_studio.variation_program import PromptComponentRevisionInput
    from generation_studio.variation_starter_library import starter_components

    first = starter_components()
    for item in first:
        fields = {key: value for key, value in item.items() if key in PromptComponentRevisionInput.model_fields}
        PromptComponentRevisionInput.model_validate(fields)
    first[0]["metadata"]["party_size"] = 8
    assert starter_components()[0]["metadata"]["party_size"] == 1


def test_json_library_items_are_additive_and_valid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from generation_studio import variation_starter_library as library
    from generation_studio.variation_program import PromptComponentRevisionInput

    json_dir = tmp_path / "prompt_library"
    json_dir.mkdir()
    (json_dir / "expression.json").write_text(
        '{"role":"expression","items":[{"slug":"wink","label":"ウインク","prompt":"winking","category":"face"}]}',
        encoding="utf-8",
    )
    (json_dir / "presets.json").write_text(
        '{"items":[{"builtin_key":"qa-portrait","name":"QA Portrait","prompt":"studio portrait","negative":"blur"}]}',
        encoding="utf-8",
    )
    monkeypatch.setattr(library, "_LIBRARY_DIR", json_dir)
    items = library.starter_components()
    legacy = {item["namespace_path"] for item in library.legacy_starter_components()}
    namespaces = [item["namespace_path"] for item in items]
    assert "builtin/expression/face/wink" in namespaces
    assert legacy <= set(namespaces)
    assert len(namespaces) == len(set(namespaces))
    for item in items:
        fields = {key: value for key, value in item.items() if key in PromptComponentRevisionInput.model_fields}
        PromptComponentRevisionInput.model_validate(fields)
    presets = library.starter_presets()
    assert [item["builtin_key"] for item in presets] == ["qa-portrait"]


@pytest.mark.asyncio
async def test_starter_presets_are_idempotent_and_do_not_resurrect_deleted(
    provisioning_db: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from generation_studio import variation_starter_library as library
    from generation_studio.models import PresetRecord, PresetRevisionRecord
    from generation_studio.variation_program_provisioning import _starter_preset_create_payload

    monkeypatch.setattr(
        library,
        "starter_presets",
        lambda: [
            {"builtin_key": "qa-portrait", "name": "QA Portrait", "prompt": "studio portrait", "negative": "blur"},
            {"builtin_key": "qa-night", "name": "QA Night", "prompt": "night street"},
        ],
    )
    first = await provision_builtin_prompt_programs(
        provisioning_db, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_ID
    )
    assert first["presets_created"] == 2
    payload = _starter_preset_create_payload({"builtin_key": "qa-portrait", "name": "QA Portrait", "prompt": "studio portrait", "negative": "blur"})
    assert payload is not None
    async with provisioning_db() as session:
        rows = (await session.scalars(select(PresetRecord))).all()
        assert len(rows) == 2
        revisions = (await session.scalars(select(PresetRevisionRecord))).all()
        keys = {str((row.metadata_json or {}).get("builtin_key")) for row in revisions}
        assert keys == {"qa-portrait", "qa-night"}
        night = next(item for item in revisions if (item.metadata_json or {}).get("builtin_key") == "qa-night")
        stable = await session.get(PresetRecord, night.preset_id)
        assert stable is not None
        stable.status = "deleted"
        await session.commit()
    replay = await provision_builtin_prompt_programs(
        provisioning_db, workspace_id=WORKSPACE_ID, project_id=PROJECT_ID, principal_id=PRINCIPAL_ID
    )
    assert replay["presets_created"] == 0
    async with provisioning_db() as session:
        rows = (await session.scalars(select(PresetRecord))).all()
        assert len(rows) == 2
        assert {row.status for row in rows} == {"active", "deleted"}


def test_starter_preset_builtin_keys_are_unique_when_present() -> None:
    from generation_studio.variation_program_provisioning import _starter_preset_create_payload
    from generation_studio.variation_starter_library import starter_presets

    items = starter_presets()
    if not items:
        return
    payloads = [_starter_preset_create_payload(item) for item in items]
    assert all(payload is not None for payload in payloads)
    keys = [str(payload["metadata"]["builtin_key"]) for payload in payloads if payload is not None]
    assert keys and len(keys) == len({key.casefold() for key in keys})


def test_library_prompts_do_not_inject_adult_woman() -> None:
    from generation_studio.variation_starter_library import starter_components, starter_presets

    for item in starter_components():
        assert "adult woman" not in str(item.get("template_source") or "").casefold(), item["namespace_path"]
    for item in starter_presets():
        assert "adult woman" not in str(item.get("prompt") or "").casefold(), item.get("builtin_key")


def test_named_character_prompts_keep_drawingspells_appearance_without_clothes() -> None:
    from generation_studio.variation_starter_library import starter_components

    invented = ("adult woman", "gentle face", "composed atmosphere", "mechanical hair ornaments")
    by_ns = {item["namespace_path"]: item for item in starter_components()}
    aoi = by_ns["builtin/character/named/kotonoha-aoi"]["template_source"].casefold()
    assert "blue hair" in aoi
    assert "red eyes" in aoi
    assert "voiceroid" in aoi
    assert "long sleeves" not in aoi
    for tag in invented:
        assert tag not in aoi
    outfit_item = by_ns["builtin/outfit/named/kotonoha-aoi-canonical"]
    assert outfit_item["label"] == "琴葉葵_通常服"
    assert "long sleeves" in outfit_item["template_source"].casefold()
    kiritan_outfit = by_ns["builtin/outfit/named/tohoku-kiritan-canonical"]
    assert kiritan_outfit["label"] == "東北きりたん_通常服"
    metan = by_ns["builtin/character/named/shikoku-metan"]["template_source"].casefold()
    assert "cyan eyes" in metan
    assert "black dress" not in metan
    tsubomi = by_ns["builtin/character/named/kizuna-akari-tsubomi"]
    assert tsubomi["label"] == "紲星あかり(蕾)"
    assert "1.5::loli, flat chest::" in tsubomi["template_source"]
    assert "white shirt" not in tsubomi["template_source"].casefold()
    tsubomi_outfit = by_ns["builtin/outfit/named/kizuna-akari-tsubomi-canonical"]
    assert tsubomi_outfit["label"] == "紲星あかり(蕾)_通常服"
    assert "beret" in tsubomi_outfit["template_source"].casefold()
    kiritan = by_ns["builtin/character/named/tohoku-kiritan"]["template_source"].casefold()
    assert "headgear" in kiritan
    assert "white kimono" not in kiritan
    kimono = by_ns["builtin/outfit/named/tohoku-kiritan-canonical"]["template_source"].casefold()
    assert "white kimono" in kimono
    for item in starter_components():
        if "/character/named/" not in item["namespace_path"]:
            continue
        source = item["template_source"].casefold()
        for tag in invented:
            assert tag not in source, item["namespace_path"]


@pytest.mark.parametrize("party_size", [1, 2, 3])
def test_starter_library_solves_real_pose_first_program(party_size: int) -> None:
    from generation_studio.variation_program import (
        PromptComponent,
        PromptComponentRevision,
        PromptComponentRevisionInput,
        PromptProgramSolver,
        builtin_character_scene_program_revision,
        builtin_prompt_schema_revision,
    )
    from generation_studio.variation_starter_library import starter_components
    components = []
    for index, item in enumerate(starter_components()):
        if item.get("component_kind") == "fragment":
            continue
        stable = PromptComponent(component_id=f"vpc_starter_{index}", role_id=item["role_id"], namespace_path=item["namespace_path"])
        fields = {key: value for key, value in item.items() if key in PromptComponentRevisionInput.model_fields}
        components.append(PromptComponentRevision.from_input(component=stable, revision_id=f"vpcr_starter_{index}", revision=1, input=PromptComponentRevisionInput.model_validate(fields)))
    plans = PromptProgramSolver(program_revision=builtin_character_scene_program_revision(), schema_revision=builtin_prompt_schema_revision(), components=components).solve(master_seed=31415, sample_count=8, requested_party_size=party_size)
    assert len(plans) == 8
    assert all(plan.party_size == party_size for plan in plans)
    assert all(len([member for member in plan.members if member.role_id == "character"]) == party_size for plan in plans)


def test_character_scene_v1_definition_is_checksum_locked() -> None:
    from generation_studio.variation_program import (
        builtin_character_scene_collection_program_input,
        builtin_character_scene_program_input,
        builtin_character_scene_program_revision,
    )

    v1 = builtin_character_scene_program_input()
    collection = builtin_character_scene_collection_program_input()
    assert v1.label == "Character Scene Pose-first"
    assert collection.label == "Character Scene Collection"
    assert v1.program_kind == collection.program_kind == "character_scene"
    assert v1.required_role_ids == collection.required_role_ids
    assert [stage.stage_id for stage in v1.stages] == ["pose", "character", "outfit", "expression", "background", "camera", "lighting"]
    assert [stage.stage_id for stage in collection.stages] == ["pose", "character", "outfit", "expression", "situation", "composition", "background", "camera", "lighting"]
    first = builtin_character_scene_program_revision()
    second = builtin_character_scene_program_revision()
    assert first.checksum == second.checksum
    assert "situation" not in {stage.stage_id for stage in first.stages}


def _starter_revisions():
    from generation_studio.variation_program import (
        PromptComponent,
        PromptComponentRevision,
        PromptComponentRevisionInput,
    )
    from generation_studio.variation_starter_library import starter_components

    components = []
    for index, item in enumerate(starter_components()):
        if item.get("component_kind") == "fragment":
            continue
        stable = PromptComponent(
            component_id=f"vpc_starter_{index}",
            role_id=item["role_id"],
            namespace_path=item["namespace_path"],
        )
        fields = {key: value for key, value in item.items() if key in PromptComponentRevisionInput.model_fields}
        components.append(
            PromptComponentRevision.from_input(
                component=stable,
                revision_id=f"vpcr_starter_{index}",
                revision=1,
                input=PromptComponentRevisionInput.model_validate(fields),
            )
        )
    return components


def test_collection_program_solves_with_optional_situation_off_and_fixed() -> None:
    from generation_studio.variation_program import (
        PromptProgramSolver,
        PromptStageOverride,
        builtin_character_scene_collection_program_revision,
        builtin_prompt_schema_revision,
    )

    components = _starter_revisions()
    situation = next(item for item in components if item.role_id == "situation")
    solver = PromptProgramSolver(
        program_revision=builtin_character_scene_collection_program_revision(),
        schema_revision=builtin_prompt_schema_revision(),
        components=components,
    )
    off_plans = solver.solve(
        master_seed=7,
        sample_count=2,
        requested_party_size=1,
        stage_overrides={"situation": PromptStageOverride(mode="off"), "composition": PromptStageOverride(mode="off")},
    )
    assert len(off_plans) == 2
    assert all(not any(member.role_id == "situation" for member in plan.members) for plan in off_plans)
    fixed_plans = solver.solve(
        master_seed=7,
        sample_count=2,
        requested_party_size=1,
        stage_overrides={
            "situation": PromptStageOverride(mode="fixed", component_revision_id=situation.component_revision_id),
            "composition": PromptStageOverride(mode="off"),
        },
    )
    assert len(fixed_plans) == 2
    assert all(
        any(member.role_id == "situation" and member.component_revision_id == situation.component_revision_id for member in plan.members)
        for plan in fixed_plans
    )
