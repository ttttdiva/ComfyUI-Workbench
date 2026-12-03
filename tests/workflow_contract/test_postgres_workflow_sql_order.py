from collections.abc import AsyncIterator
from typing import Any
import re

import pytest
from sqlalchemy import CheckConstraint, MetaData, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from generation_studio.domain import DomainError, MembershipRole, ScopeContext
from generation_studio.image_workflows import ensure_builtin_image_workflows
from generation_studio.models import Base, Principal, Project, Workspace, WorkflowVersion
from generation_studio.workflow import PostgresWorkflowRegistry


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_workflow_order(_type: Any, _compiler: Any, **_kw: Any) -> str:
    return "JSON"


_TABLES = (
    "principals",
    "workspaces",
    "projects",
    "workflow_definitions",
    "workflow_versions",
    "workflow_capabilities",
    "idempotency_keys",
)

WORKSPACE_ID = "wsp_workflow_order_01"
PROJECT_ID = "prj_workflow_order_01"
PRINCIPAL_ID = "prn_workflow_order_01"


def _scope() -> ScopeContext:
    return ScopeContext(
        principal_id=PRINCIPAL_ID,
        session_id="ses_workflow_order_01",
        workspace_id=WORKSPACE_ID,
        project_id=PROJECT_ID,
        role=MembershipRole.OWNER,
    )


def _sqlite_metadata() -> MetaData:
    metadata = MetaData()
    for name in _TABLES:
        Base.metadata.tables[name].to_metadata(metadata)
    # PostgreSQL regex/check syntax is outside this ordering fixture; retain
    # all FK constraints so an incorrect flush order fails under SQLite too.
    for table in metadata.tables.values():
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
    return metadata


@pytest.fixture
async def workflow_order_db() -> AsyncIterator[tuple[async_sessionmaker[AsyncSession], list[str]]]:
    engine: AsyncEngine = create_async_engine("sqlite+aiosqlite:///:memory:")
    statements: list[str] = []

    @event.listens_for(engine.sync_engine, "connect")
    def _enable_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def _capture_workflow_sql(
        _connection: Any,
        _cursor: Any,
        statement: str,
        _parameters: Any,
        _context: Any,
        _executemany: bool,
    ) -> None:
        if statement.lstrip().upper().startswith(("INSERT INTO", "SELECT", "UPDATE", "DELETE")):
            statements.append(statement)

    async with engine.begin() as connection:
        await connection.run_sync(_sqlite_metadata().create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        async with factory() as session:
            session.add(Principal(id=PRINCIPAL_ID, display_name="Workflow ordering"))
            await session.commit()
            session.add(Workspace(id=WORKSPACE_ID, name="Workflow ordering"))
            await session.commit()
            session.add(Project(id=PROJECT_ID, workspace_id=WORKSPACE_ID, name="Workflow ordering"))
            await session.commit()
        yield factory, statements
    finally:
        await engine.dispose()


def _insert_tables(statements: list[str]) -> list[str]:
    result: list[str] = []
    for statement in statements:
        match = re.search(r"INSERT INTO [\"']?([A-Za-z0-9_]+)", statement, re.I)
        if match:
            result.append(match.group(1).lower())
    return result


def _payload(scope: ScopeContext, name: str) -> dict[str, Any]:
    return {
        "workspace_id": scope.workspace_id,
        "project_id": scope.project_id,
        "name": name,
        "output_slots": ["image"],
        "api_graph": {"1": {"class_type": "KSampler", "inputs": {}}},
    }


@pytest.mark.asyncio
async def test_anima_existing_receipt_resolves_at_api_workflow_boundary_without_writes(workflow_order_db):
    from types import SimpleNamespace
    from fastapi import HTTPException
    from apps.api.main import _ensure_image_workflow_refs
    from generation_studio.pipeline_executor import PostgresWorkflowRegistry as ExecutionRegistry

    factory, statements = workflow_order_db
    scope = _scope()
    registry = PostgresWorkflowRegistry(factory)
    existing = await ensure_builtin_image_workflows(registry, scope=scope, family_id="builtin_anima")
    selection = {"workflow_binding": {"workflow": "builtin_anima"},
                 "provider_model_id": "animaCatTower_v11.safetensors"}
    with pytest.raises(HTTPException) as failure:
        await _ensure_image_workflow_refs(SimpleNamespace(workflow_registry=ExecutionRegistry(factory)), selection, scope=scope)
    assert failure.value.status_code == 503
    assert failure.value.detail["code"] == "workflow_unavailable"
    statements.clear()
    refs = await _ensure_image_workflow_refs(SimpleNamespace(workflow_registry=registry), selection, scope=scope)
    assert refs["workflow_version_id"] == existing["workflow_version_id"]
    assert not any(statement.lstrip().upper().startswith(("INSERT", "UPDATE", "DELETE")) for statement in statements)


@pytest.mark.asyncio
async def test_workflow_definition_flushes_fk_parents_before_children(
    workflow_order_db: tuple[async_sessionmaker[AsyncSession], list[str]],
) -> None:
    factory, statements = workflow_order_db
    scope = _scope()
    registry = PostgresWorkflowRegistry(factory)
    first = await registry.create_definition(scope, _payload(scope, "ordered"), idempotency_key="workflow-order-001")
    await registry.create_version(scope, first["workflow_definition_id"], _payload(scope, "ordered v2"), idempotency_key="workflow-order-002")

    inserts = _insert_tables(statements)
    # Seed INSERTs precede registry writes; assert the two registry mutation
    # sequences independently so a future fixture seed change is harmless.
    workflow_inserts = [item for item in inserts if item in {"workflow_definitions", "workflow_versions", "workflow_capabilities", "idempotency_keys"}]
    assert workflow_inserts[:4] == ["workflow_definitions", "workflow_versions", "workflow_capabilities", "idempotency_keys"]
    assert workflow_inserts[4:] == ["workflow_versions", "workflow_capabilities", "idempotency_keys"]


@pytest.mark.asyncio
async def test_locked_version_load_probes_then_locks_definition_before_version(
    workflow_order_db: tuple[async_sessionmaker[AsyncSession], list[str]],
) -> None:
    factory, statements = workflow_order_db
    scope = _scope()
    registry = PostgresWorkflowRegistry(factory)
    created = await registry.create_definition(scope, _payload(scope, "lock ordering"), idempotency_key="workflow-lock-001")
    async with factory() as session:
        start = len(statements)
        await registry._load_version(session, scope, created["workflow_version_id"], lock=True)
    selects = [statement.lower() for statement in statements[start:] if statement.lstrip().upper().startswith("SELECT")]
    assert len(selects) >= 3
    assert "from workflow_versions" in selects[0]
    assert "from workflow_definitions" in selects[1]
    assert "from workflow_versions" in selects[2]


@pytest.mark.asyncio
async def test_retired_inpaint_replays_prior_writes_but_rejects_new_writes(workflow_order_db, monkeypatch):
    """旧weightが現行inventoryになくても登録済みresponse/hashを再生する。"""
    import generation_studio.workflow as workflow_module
    from generation_studio.anima_reference import LEGACY_INPAINT_FILENAME, AnimaReferenceError

    factory, _statements = workflow_order_db
    scope = _scope()
    registry = PostgresWorkflowRegistry(factory)
    payload = _payload(scope, "saved Kohya workflow")
    payload["api_graph"] = {"1": {"class_type": "ModelPatchLoader", "inputs": {"name": LEGACY_INPAINT_FILENAME}}}
    with monkeypatch.context() as patch:
        patch.setattr(workflow_module, "reject_retired_inpaint_graph", lambda _graph: None)
        first = await registry.create_definition(scope, payload, idempotency_key="old-kohya-definition")
        version = await registry.create_version(scope, first["workflow_definition_id"], payload, idempotency_key="old-kohya-version")
    import json
    canonical = lambda value: json.loads(json.dumps(value, default=str))
    assert canonical(await registry.create_definition(scope, payload, idempotency_key="old-kohya-definition")) == canonical(first)
    assert canonical(await registry.create_version(scope, first["workflow_definition_id"], payload, idempotency_key="old-kohya-version")) == canonical(version)
    loaded = await registry.get_version(scope, version["workflow_version_id"])
    assert loaded["compiled_graph"]["1"]["inputs"]["name"] == LEGACY_INPAINT_FILENAME
    assert loaded["compiled_graph_hash"] == version["compiled_graph_hash"]
    with pytest.raises(AnimaReferenceError, match="retired"):
        await registry.create_definition(scope, payload, idempotency_key="new-kohya-definition")
    with pytest.raises(AnimaReferenceError, match="retired"):
        await registry.create_version(scope, first["workflow_definition_id"], payload, idempotency_key="new-kohya-version")


@pytest.mark.asyncio
@pytest.mark.parametrize("role", [MembershipRole.EDITOR, MembershipRole.WORKER])
@pytest.mark.parametrize("family", ["builtin_anima", "builtin_sdxl", "builtin_anima_lavender"])
async def test_registered_builtin_is_read_only_for_non_admin(
    workflow_order_db, monkeypatch, role, family
):
    factory, statements = workflow_order_db
    registry = PostgresWorkflowRegistry(factory)
    owner = _scope()
    expected = await ensure_builtin_image_workflows(registry, scope=owner, family_id=family)
    reader = owner.model_copy(update={"principal_id": "prn_companion_reader01", "role": role})

    async def forbidden_write(*args, **kwargs):
        pytest.fail("限定preflightがWorkflow登録を呼び出した")

    monkeypatch.setattr(registry, "create_definition", forbidden_write)
    monkeypatch.setattr(registry, "create_version", forbidden_write)
    statements.clear()
    actual = await ensure_builtin_image_workflows(registry, scope=reader, family_id=family)
    for key in (
        "workflow_definition_id",
        "workflow_version_id",
        "definition_hash",
        "compiled_graph_hash",
        "compiler_version",
    ):
        assert actual[key] == expected[key]
    assert not _insert_tables(statements)
    assert statements and all(
        statement.lstrip().upper().startswith("SELECT") for statement in statements
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid", ["missing", "other_project", "semantic", "graph", "compiler", "mutable"]
)
async def test_non_admin_builtin_does_not_register_or_accept_mismatched_version(
    workflow_order_db, monkeypatch, invalid
):
    factory, statements = workflow_order_db
    registry = PostgresWorkflowRegistry(factory)
    owner = _scope()
    if invalid != "missing":
        expected = await ensure_builtin_image_workflows(
            registry, scope=owner, family_id="builtin_anima"
        )
        async with factory() as session:
            row = await session.get(WorkflowVersion, expected["workflow_version_id"])
            if invalid == "semantic":
                row.studio_definition_json = {
                    **row.studio_definition_json,
                    "description": "synthetic tamper",
                }
            elif invalid == "graph":
                row.compiled_graph_json = {"1": {"class_type": "UntrustedNode", "inputs": {}}}
            elif invalid == "compiler":
                row.compiler_version = "other-compiler/9"
            elif invalid == "mutable":
                row.immutable = False
            await session.commit()
    reader = owner.model_copy(
        update={"principal_id": "prn_companion_reader01", "role": MembershipRole.EDITOR}
    )
    if invalid == "other_project":
        reader = reader.model_copy(update={"project_id": "prj_other_project01"})

    async def forbidden_write(*args, **kwargs):
        pytest.fail("不一致のWorkflowを登録した")

    monkeypatch.setattr(registry, "create_definition", forbidden_write)
    monkeypatch.setattr(registry, "create_version", forbidden_write)
    statements.clear()
    with pytest.raises(DomainError):
        await ensure_builtin_image_workflows(registry, scope=reader, family_id="builtin_anima")
    assert not _insert_tables(statements)
