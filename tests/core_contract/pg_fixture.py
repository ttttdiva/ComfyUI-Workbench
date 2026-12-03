"""Core Image契約用の専用PostgreSQL fixture。

このモジュールはテストから直接呼び出せるよう、クラスタの起動や環境変数を
管理せず、渡された専用DSNへ決定的なテナント行だけを投入する。クラスタの
ライフサイクルは ``scripts/run-core-contract-pg.py`` が所有する。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from hashlib import sha256

from generation_studio import models
from sqlalchemy import func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

_FIXTURE_TIME = datetime(2026, 1, 1, 0, 0, tzinfo=UTC)


@dataclass(frozen=True)
class CoreContractFixture:
    """投入したscopeとworkflow/profileのopaque ID。

    IDはログに保存しても秘密にならないsynthetic値だが、runnerのreceiptには
    scopeの存在だけを記録し、データベース行そのものは書き出さない。
    """

    workspace_id: str
    project_id: str
    owner_principal_id: str
    admin_principal_id: str
    editor_principal_id: str
    workflow_definition_id: str
    workflow_version_id: str
    render_profile_id: str


def _sha256(value: str) -> str:
    return sha256(value.encode("utf-8")).hexdigest()


def _fixture_ids() -> CoreContractFixture:
    return CoreContractFixture(
        workspace_id="wsp_core_contract_fixture",
        project_id="prj_core_contract_fixture",
        owner_principal_id="prn_core_contract_owner",
        admin_principal_id="prn_core_contract_admin",
        editor_principal_id="prn_core_contract_editor",
        workflow_definition_id="wfd_core_contract_fixture",
        workflow_version_id="wfv_core_contract_fixture",
        render_profile_id="rpf_core_contract_fixture",
    )


async def seed_core_contract_fixture(database_url: str) -> CoreContractFixture:
    """Core Image crosswalkの前提行を専用DBへ一度だけ投入する。

    Project/membershipはowner・admin・editorの3行を持ち、WorkflowVersionは
    同じworkspace/projectのWorkflowDefinitionを参照する。RenderProfileは
    そのversionを参照し、enabledかつverifiedにする。fixture専用DB名と空の
    Projectテーブルを確認し、既存行があれば暗黙に再利用せず失敗させる。
    runnerはこのhelperへ自分で作ったclusterのDSNだけを渡す。
    """

    fixture = _fixture_ids()
    engine = create_async_engine(database_url, pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False, autoflush=False)
    try:
        async with factory() as session:
            expected_database = make_url(database_url).database
            if expected_database != "core_contract_fixture":
                raise RuntimeError("core contract fixture requires the dedicated core_contract_fixture database")
            current_database = await session.scalar(text("select current_database()"))
            if current_database != expected_database:
                raise RuntimeError("core contract fixture database identity mismatch")
            existing_projects = await session.scalar(select(func.count()).select_from(models.Project))
            if existing_projects != 0:
                raise RuntimeError("core contract fixture database is not empty")
            await _seed(session, fixture)
            await session.commit()
    finally:
        await engine.dispose()
    return fixture


async def _seed(session: AsyncSession, fixture: CoreContractFixture) -> None:
    """Synthetic tenantをFK順に追加する。"""

    workspace = models.Workspace(
        id=fixture.workspace_id,
        name="Core Contract Fixture Workspace",
        policy_version=1,
        created_at=_FIXTURE_TIME,
    )
    project = models.Project(
        id=fixture.project_id,
        workspace_id=fixture.workspace_id,
        name="Core Contract Fixture Project",
        archived=False,
        created_at=_FIXTURE_TIME,
    )
    principals = [
        models.Principal(
            id=principal_id,
            principal_type="human",
            display_name=role.title(),
            disabled=False,
            created_at=_FIXTURE_TIME + timedelta(seconds=index),
        )
        for index, (principal_id, role) in enumerate(
            (
                (fixture.owner_principal_id, "owner"),
                (fixture.admin_principal_id, "admin"),
                (fixture.editor_principal_id, "editor"),
            )
        )
    ]
    workspace_memberships = [
        models.WorkspaceMembership(
            principal_id=principal.id,
            workspace_id=fixture.workspace_id,
            role=role,
            policy_version=1,
            created_at=_FIXTURE_TIME + timedelta(seconds=index),
        )
        for index, (principal, role) in enumerate(
            zip(principals, ("owner", "admin", "editor"), strict=True)
        )
    ]
    project_memberships = [
        models.ProjectMembership(
            principal_id=principal.id,
            workspace_id=fixture.workspace_id,
            project_id=fixture.project_id,
            role=role,
            created_at=_FIXTURE_TIME + timedelta(seconds=index),
        )
        for index, (principal, role) in enumerate(
            zip(principals, ("owner", "admin", "editor"), strict=True)
        )
    ]
    definition_hash = _sha256("core-contract-workflow-definition-v1")
    compiled_hash = _sha256("core-contract-workflow-compiled-v1")
    definition = models.WorkflowDefinition(
        id=fixture.workflow_definition_id,
        workspace_id=fixture.workspace_id,
        project_id=fixture.project_id,
        name="Core Contract Fixture Workflow",
        description="Deterministic workflow registry row for the Core Image contract.",
        capability_json={"required": ["CheckpointLoaderSimple"]},
        active_version_id=None,
        created_at=_FIXTURE_TIME,
    )
    workflow = models.WorkflowVersion(
        id=fixture.workflow_version_id,
        workspace_id=fixture.workspace_id,
        project_id=fixture.project_id,
        definition_id=fixture.workflow_definition_id,
        version=1,
        definition_hash=definition_hash,
        studio_definition_json={"kind": "image", "fixture": "core-contract"},
        ui_source_ref="fixture://core-contract/workflow-v1",
        compiled_graph_json={"1": {"class_type": "CheckpointLoaderSimple"}},
        compiled_graph_hash=compiled_hash,
        compiler_version="core-contract-fixture-v1",
        immutable=True,
        created_at=_FIXTURE_TIME,
    )
    profile = models.RenderProfileRecord(
        id=fixture.render_profile_id,
        workspace_id=fixture.workspace_id,
        project_id=fixture.project_id,
        label="Core Contract Fixture Profile",
        workflow_version_id=fixture.workflow_version_id,
        required_models_json=[],
        required_custom_nodes_json=[],
        capability_ids_json=[],
        enabled=True,
        verification="verified",
        evidence_json={"source": "core-contract-fixture", "version": 1},
        image_execution_binding_json=None,
        created_at=_FIXTURE_TIME,
    )
    # SQLAlchemyのrelationship未定義なfoundation modelではadd_allだけだと
    # table名順にProjectが先にinsertされることがあるため、FKの段階ごとに
    # flushしてseed順を明示する。
    session.add(workspace)
    await session.flush()
    session.add_all(principals)
    await session.flush()
    session.add(project)
    await session.flush()
    session.add_all(workspace_memberships)
    await session.flush()
    session.add_all(project_memberships)
    await session.flush()
    session.add(definition)
    await session.flush()
    session.add(workflow)
    await session.flush()
    session.add(profile)
    await session.flush()
    # workflow_definitions.active_version_idの循環FKは、versionをinsertした
    # 後で確定する。これによりseed自体もproductionの登録経路と同じ整合性を
    # 通る。
    definition.active_version_id = workflow.id
    await session.flush()


__all__ = ["CoreContractFixture", "seed_core_contract_fixture"]
