"""新規Projectの本番HTTP作成・scope切替・Style用source previewを検証する。

永続repositoryをSQLiteで検証するdouble。PostgreSQLのlock検証は代替しない。
Program/Schemaをfixtureで作らず、実create_appの作成経路に初期化を要求する。
"""
from types import SimpleNamespace

import httpx
import pytest
from generation_studio import variation_program_provisioning as provisioning
from generation_studio.auth_postgres import PostgresAuthLifecycle
from generation_studio.models import (
    Base,
    Principal,
    Project,
    ProjectMembership,
    VariationPromptProgramRecord,
    VariationPromptSchemaRecord,
    Workspace,
    WorkspaceMembership,
)
from generation_studio.qwen_image21_provider import QwenImage21Config
from generation_studio.security import TokenService
from generation_studio.variation_program import (
    builtin_direct_compose_program_input,
    builtin_prompt_schema_input,
)
from sqlalchemy import CheckConstraint, MetaData, func, select, update
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from apps.api import main


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(_type, _compiler, **_kw):
    return "JSON"


WORKSPACE = "wsp_projectinitialize"
PRINCIPAL = "prn_projectinitialize"
DEFAULT_PROJECT = "prj_projectinitialize"


@pytest.fixture
async def project_app(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'projects.db'}")
    names = {
        "principals", "workspaces", "projects", "workspace_memberships",
        "project_memberships", "project_create_idempotency", "sessions",
        "refresh_token_families", "refresh_token_records", "presets", "preset_revisions",
        # 認証経路がcompanion bindingを参照するため、doubleにも表を持たせる。
        "companion_session_bindings",
    } | {name for name in Base.metadata.tables if name.startswith("variation_")}
    # FKの参照先だけを追加する。SQLiteで使用できないPG CHECKはdoubleから外す。
    while True:
        added = {fk.column.table.name for name in names for fk in Base.metadata.tables[name].foreign_keys}
        if added <= names:
            break
        names |= added
    metadata = MetaData()
    for name in sorted(names):
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
        for column in table.columns:
            if column.server_default is not None and "::jsonb" in str(column.server_default.arg):
                column.server_default = None
    async with engine.begin() as connection:
        await connection.run_sync(metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    async with factory() as session:
        session.add_all([
            Principal(id=PRINCIPAL, display_name="初期化試験"),
            Workspace(id=WORKSPACE, name="初期化試験"),
        ])
        await session.flush()
        session.add(Project(id=DEFAULT_PROJECT, workspace_id=WORKSPACE, name="既定project"))
        await session.flush()
        session.add_all([
            WorkspaceMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE, role="owner"),
            ProjectMembership(principal_id=PRINCIPAL, workspace_id=WORKSPACE,
                              project_id=DEFAULT_PROJECT, role="viewer"),
        ])
        await session.commit()
    token_service = TokenService(pepper="project-initialization-test-only")
    lifecycle = PostgresAuthLifecycle(factory, token_service)
    credentials = await lifecycle.issue(PRINCIPAL, WORKSPACE, DEFAULT_PROJECT)
    monkeypatch.setattr(main, "create_engine", lambda _url: engine)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    app = main.create_app(
        database_url="postgresql+asyncpg://fixture/isolated",
        auth_lifecycle=lifecycle,
        token_service=token_service,
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test",
        headers={"Authorization": f"Bearer {credentials.access_token}"},
    ) as client:
        try:
            yield SimpleNamespace(app=app, client=client, factory=factory, lifecycle=lifecycle)
        finally:
            await engine.dispose()


async def _create(h, key="project-initialize-001"):
    return await h.client.post("/api/v1/projects", json={"label": "新規制作", "idempotency_key": key})


async def _switch(h, project_id):
    response = await h.client.post("/api/v1/session/project", json={"project_id": project_id})
    assert response.status_code == 200, response.text
    assert response.json()["scope"]["project_id"] == project_id
    assert (await h.client.get("/api/v1/session")).json()["scope"]["project_id"] == project_id


async def _catalog(h):
    programs = await h.client.get("/api/v1/variation-programs")
    schemas = await h.client.get("/api/v1/variation-prompt-schemas")
    assert programs.status_code == schemas.status_code == 200, (programs.text, schemas.text)
    return programs.json(), schemas.json()


async def test_project_create_switch_to_builtin_catalog_and_style_source_preview(project_app):
    h = project_app
    # 現project viewerでもworkspace ownerなら新project作成と初期化が許可される。
    assert await _catalog(h) == ([], [])
    created = await _create(h)
    assert created.status_code == 201, created.text
    project_id = created.json()["project_id"]
    assert await _catalog(h) == ([], [])  # 作成だけではscopeを切り替えない。
    await _switch(h, project_id)
    programs, schemas = await _catalog(h)
    assert len(programs) == 3 and len(schemas) == 1
    ids = provisioning.scoped_builtin_prompt_ids(WORKSPACE, project_id)
    program = next(row for row in programs if row["program_id"] == ids["program_id"])
    assert schemas[0]["schema_id"] == ids["schema_id"]
    image_catalog = (await h.client.get("/api/v1/image-generation/catalog")).json()
    selection = next(row for row in image_catalog["selections"] if row.get("provider_family") == "qwen")
    response = await h.client.post("/api/v1/variation-program-previews", json={
        "program_revision_id": program["latest_revision_id"],
        "prompt_schema_revision_id": schemas[0]["latest_revision_id"],
        "requested_party_size": 1, "sample_count": 1, "stage_overrides": [],
        "image_request": {
            "prompt": "a quiet garden", "image_model_selection_id": selection["image_model_selection_id"],
            "width": 512, "height": 512, "size_preset_id": "custom",
            "generation_settings": {"steps": 40, "scale": 1.0},
        },
        "idempotency_key": "new-project-style-source-001",
    })
    assert response.status_code == 201, response.text
    preview = response.json()
    assert preview["combinations"][0]["combination_id"]
    assert preview["combinations"][0]["positive_prompt"] == "a quiet garden"
    assert (await _create(h)).json() == created.json()
    assert await _catalog(h) == (programs, schemas)
    await _switch(h, DEFAULT_PROJECT)
    assert await _catalog(h) == ([], [])
    assert (await h.client.get(f"/api/v1/variation-programs/{program['program_id']}")).status_code == 404
    second = await _create(h, key="project-initialize-002")
    assert second.status_code == 201, second.text
    await _switch(h, second.json()["project_id"])
    second_programs, second_schemas = await _catalog(h)
    assert len(second_programs) == 3 and len(second_schemas) == 1
    assert {row["program_id"] for row in programs}.isdisjoint(
        row["program_id"] for row in second_programs
    )
    assert schemas[0]["schema_id"] != second_schemas[0]["schema_id"]


async def test_project_initialization_failure_is_retryable_without_duplicate_project(project_app, monkeypatch):
    h = project_app
    original = provisioning._provision_starter_components

    async def fail(*_args, **_kwargs):
        raise RuntimeError("fixture-private-database-detail")

    monkeypatch.setattr(provisioning, "_provision_starter_components", fail)
    failed = await _create(h)
    assert failed.status_code == 503, failed.text
    assert "fixture-private-database-detail" not in failed.text
    async with h.factory() as session:
        assert await session.scalar(select(func.count()).select_from(Project)) == 2
        assert await session.scalar(select(func.count()).select_from(VariationPromptProgramRecord)) == 0
        assert await session.scalar(select(func.count()).select_from(VariationPromptSchemaRecord)) == 0
    monkeypatch.setattr(provisioning, "_provision_starter_components", original)
    succeeded = await _create(h)
    assert succeeded.status_code == 201, succeeded.text
    async with h.factory() as session:
        assert await session.scalar(select(func.count()).select_from(Project)) == 2
        assert await session.scalar(select(func.count()).select_from(VariationPromptProgramRecord)) == 3
        assert await session.scalar(select(func.count()).select_from(VariationPromptSchemaRecord)) == 1
        assert await session.scalar(select(func.count()).select_from(Base.metadata.tables["project_create_idempotency"])) == 1
        assert await session.scalar(select(func.count()).select_from(ProjectMembership)) == 2
    assert (await _create(h)).json() == succeeded.json()


@pytest.mark.parametrize("target_role", ["viewer", "worker", None, "archived"])
async def test_empty_project_replay_never_initializes_unwritable_target(project_app, monkeypatch, target_role):
    h = project_app
    original = provisioning.provision_builtin_prompt_programs

    async def deferred(*_args, **_kwargs):
        return {"noop": True}

    monkeypatch.setattr(provisioning, "provision_builtin_prompt_programs", deferred)
    created = await _create(h)
    assert created.status_code == 201
    project_id = created.json()["project_id"]
    monkeypatch.setattr(provisioning, "provision_builtin_prompt_programs", original)
    async with h.factory() as session:
        member = await session.scalar(select(ProjectMembership).where(ProjectMembership.project_id == project_id))
        if target_role is None:
            await session.delete(member)
        elif target_role == "archived":
            await session.execute(update(Project).where(Project.id == project_id).values(archived=True))
        else:
            member.role = target_role
        await session.commit()
    replay = await _create(h)
    assert replay.status_code == 201, replay.text
    async with h.factory() as session:
        assert await session.scalar(select(func.count()).select_from(VariationPromptProgramRecord)) == 0
        assert await session.scalar(select(func.count()).select_from(VariationPromptSchemaRecord)) == 0


async def test_workspace_viewer_cannot_create_or_provision_project(project_app):
    h = project_app
    async with h.factory() as session:
        await session.execute(update(WorkspaceMembership).values(role="viewer"))
        await session.commit()
    response = await _create(h)
    assert response.status_code == 404, response.text  # ScopeViolationは既存の秘匿404契約。
    async with h.factory() as session:
        assert await session.scalar(select(func.count()).select_from(Project)) == 1
        assert await session.scalar(select(func.count()).select_from(VariationPromptProgramRecord)) == 0


async def test_project_create_replay_preserves_user_and_archived_catalog(project_app):
    h = project_app
    created = await _create(h)
    assert created.status_code == 201
    await _switch(h, created.json()["project_id"])
    programs, _schemas = await _catalog(h)
    original = programs[0]
    archived = await h.client.post(f"/api/v1/variation-programs/{original['program_id']}/archive", json={})
    assert archived.status_code == 200, archived.text
    user = await h.client.post("/api/v1/variation-programs", json={
        **builtin_direct_compose_program_input().model_dump(mode="json"),
        "label": "利用者定義", "idempotency_key": "user-project-program-001",
    })
    assert user.status_code == 201, user.text
    before = await _catalog(h)
    assert (await _create(h)).json() == created.json()
    assert await _catalog(h) == before


async def test_project_replay_preserves_schema_only_catalog(project_app, monkeypatch):
    h = project_app
    original = provisioning.provision_builtin_prompt_programs

    async def deferred(*_args, **_kwargs):
        return {"noop": True}

    monkeypatch.setattr(provisioning, "provision_builtin_prompt_programs", deferred)
    created = await _create(h)
    assert created.status_code == 201
    monkeypatch.setattr(provisioning, "provision_builtin_prompt_programs", original)
    await _switch(h, created.json()["project_id"])
    user = await h.client.post("/api/v1/variation-prompt-schemas", json={
        **builtin_prompt_schema_input().model_dump(mode="json"),
        "label": "利用者Schema", "idempotency_key": "user-project-schema-001",
    })
    assert user.status_code == 201, user.text
    before = await _catalog(h)
    assert before[0] == [] and len(before[1]) == 1
    assert (await _create(h)).json() == created.json()
    assert await _catalog(h) == before
