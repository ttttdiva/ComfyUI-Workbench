"""SQL保存済みStyleのmember復元と、本番HTTP→永続Run→worker検証の回帰。

SQLiteはSQLAlchemy repositoryの永続化・projectionを検証するdoubleであり、
PostgreSQL固有のCHECK・ロック・同時実行の受入証拠にはしない。
"""

import re
from copy import deepcopy
from importlib import import_module
from types import SimpleNamespace

import httpx
import pytest
from generation_studio.domain import MembershipRole, ScopeContext
from generation_studio.models import (
    Base,
    OutboxEvent,
    Principal,
    Project,
    Run,
    VariationCombinationComponentMemberRecord,
    VariationCombinationRecord,
    Workspace,
)
from generation_studio.qwen_image21_provider import QwenImage21Config
from generation_studio.repository import PostgresRunStore
from generation_studio.security import FakeScopeResolver
from generation_studio.storage import CasStorage
from generation_studio.variation_program import (
    builtin_direct_compose_program_input,
    builtin_prompt_schema_input,
)
from generation_studio.variation_program_postgres import (
    PostgresPromptProgramStore,
    PromptProgramNotFound,
)
from generation_studio.variation_style import digest, validate_style_execution
from generation_studio.variation_style_store import PostgresStyleComparisonStore
from sqlalchemy import JSON, CheckConstraint, MetaData, event, func, select, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.sql.elements import TextClause

from apps.api import main
from apps.api.variation_style_routes import BASE
from apps.worker.runner import _variation_lineage


@compiles(JSONB, "sqlite")
def _sqlite_jsonb(_type, _compiler, **_kwargs):
    return "JSON"


class _SQLiteSession(AsyncSession):
    """Styleのparameterized SQLをSQLite構文に限定変換するfixture。"""

    async def execute(self, statement, *args, **kwargs):
        if isinstance(statement, TextClause):
            sql = re.sub(r"CAST\((:\w+) AS jsonb\)", r"\1", statement.text)
            sql = sql.replace(" FOR UPDATE", "")
            sql = sql.replace("UPDATE variation_style_attempts a SET", "UPDATE variation_style_attempts AS a SET")
            statement = text(sql)
            if sql.lstrip().startswith("SELECT"):
                # asyncpgと同じJSON decodingだけを付与し、問い合わせ条件は変えない。
                selected = sql.split("FROM", 1)[0]
                columns = {name: JSON for name in re.findall(r"\b(\w+_json)\b", selected)}
                if columns:
                    statement = statement.columns(**columns)
        return await super().execute(statement, *args, **kwargs)


def _metadata():
    names = {
        "principals", "workspaces", "projects", "workspace_memberships",
        "project_memberships", "presets", "preset_revisions", "runs",
        "idempotency_keys", "outbox_events",
    } | {name for name in Base.metadata.tables if name.startswith("variation_")}
    while True:
        parents = {fk.column.table.name for name in names for fk in Base.metadata.tables[name].foreign_keys}
        if parents <= names:
            break
        names |= parents
    metadata = MetaData()
    for name in sorted(names):
        table = Base.metadata.tables[name].to_metadata(metadata)
        for constraint in list(table.constraints):
            if isinstance(constraint, CheckConstraint):
                table.constraints.remove(constraint)
        for column in table.columns:
            if "::jsonb" in str(getattr(column.server_default, "arg", "")):
                column.server_default = None
    return metadata


@pytest.fixture
async def sql_style(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'style.db'}")
    # ORM外で定義されたStyle tablesも実migrationのDDLから生成する。
    migration = import_module("db.migrations.versions.0046_variation_style_comparison")
    statements = []
    monkeypatch.setattr(migration, "op", SimpleNamespace(
        get_bind=lambda: SimpleNamespace(dialect=SimpleNamespace(name="postgresql")),
        execute=statements.append,
    ))
    migration.upgrade()
    async with engine.begin() as connection:
        await connection.run_sync(_metadata().create_all)
        for sql in statements:
            sql = re.sub(r"CHECK\((?:[^()]|\([^()]*\))*\)", "", sql)
            sql = sql.replace("DEFAULT now()", "DEFAULT CURRENT_TIMESTAMP")
            await connection.execute(text(sql))
    factory = async_sessionmaker(engine, class_=_SQLiteSession, expire_on_commit=False, autoflush=False)
    # SQLiteには非PK Identityがないため、outbox sequenceだけfixtureで採番する。
    sequence = iter(range(1, 1000))

    def _outbox_sequence(_mapper, _connection, row):
        row.sequence = next(sequence)

    event.listen(OutboxEvent, "before_insert", _outbox_sequence)
    scope = ScopeContext(
        principal_id="prn_stylesql", session_id="ses_stylesql",
        workspace_id="wsp_stylesql", project_id="prj_stylesql", role=MembershipRole.OWNER,
    )
    foreign = scope.model_copy(update={"project_id": "prj_stylesqlforeign"})
    async with factory() as session:
        session.add_all([
            Principal(id=scope.principal_id, display_name="SQL Style試験"),
            Workspace(id=scope.workspace_id, name="SQL Style試験"),
        ])
        await session.flush()
        session.add_all([
            Project(id=scope.project_id, workspace_id=scope.workspace_id, name="対象"),
            Project(id=foreign.project_id, workspace_id=scope.workspace_id, name="別Project"),
        ])
        await session.commit()
    auth = FakeScopeResolver(scope)
    monkeypatch.setattr(main, "create_engine", lambda _url: engine)
    monkeypatch.setattr(main, "create_session_factory", lambda _engine: factory)
    monkeypatch.setattr(QwenImage21Config, "readiness", lambda self: None)
    monkeypatch.setenv("NOVELAI_PERSISTENT_API_TOKEN", "pst-synthetic-sql-lineage-test")
    app = main.create_app(
        database_url="postgresql+asyncpg://fixture/isolated", auth_resolver=auth,
        storage=CasStorage(tmp_path / "cas"),
        image_generation_capabilities=({"enabled": False, "configured": False},),
    )
    studio = app.state.studio
    assert isinstance(studio.variation_program_store, PostgresPromptProgramStore)
    assert isinstance(studio.run_store, PostgresRunStore)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        try:
            program = await studio.variation_program_store.create_program(
                scope, builtin_direct_compose_program_input().model_dump(mode="json"),
                idempotency_key="style-sql-program",
            )
            schema = await studio.variation_program_store.create_schema(
                scope, builtin_prompt_schema_input().model_dump(mode="json"),
                idempotency_key="style-sql-schema",
            )
            catalog = (await client.get("/api/v1/image-generation/catalog")).json()
            selection = next(row for row in catalog["selections"] if row.get("provider_family") == "qwen")
            components = []
            for role, namespace, label, prompt in (
                ("background", "background/sql/garden", "固定した庭園", "flower garden"),
                ("style", "style/sql/watercolor", "水彩", "watercolor texture"),
                ("style", "style/sql/ink", "線画", "ink lines"),
            ):
                response = await client.post("/api/v1/variation-components", json={
                    "role_id": role, "namespace_path": namespace, "label": label,
                    "template_source": prompt, "default_category": "positive",
                    "idempotency_key": "component-" + namespace.replace("/", "-"),
                })
                assert response.status_code == 201, response.text
                components.append(response.json())
            preview_request = {
                "program_revision_id": program["latest_revision"]["program_revision_id"],
                "prompt_schema_revision_id": schema["latest_revision"]["schema_revision_id"],
                "requested_party_size": 1, "sample_count": 1,
                "stage_overrides": [{
                    "stage_id": "background", "mode": "fixed",
                    "fixed_component_revision_id": components[0]["latest_revision_id"],
                }],
                "image_request": {
                    "prompt": "a quiet garden",
                    "image_model_selection_id": selection["image_model_selection_id"],
                    "width": 512, "height": 512, "size_preset_id": "custom",
                    "generation_settings": {"steps": 40, "scale": 1.0},
                },
                "idempotency_key": "style-sql-source-preview",
            }
            response = await client.post("/api/v1/variation-program-previews", json=preview_request)
            assert response.status_code == 201, response.text
            preview = response.json()
            request = {
                "source_preview_id": preview["preview_id"],
                "source_combination_id": preview["combinations"][0]["combination_id"],
                "styles": [{"component_id": row["component_id"], "component_revision_id": row["latest_revision_id"]} for row in components[1:]],
                "image_seeds": ["0", "1"], "idempotency_key": "style-sql-comparison",
            }
            yield SimpleNamespace(
                app=app, client=client, factory=factory, scope=scope, foreign=foreign,
                auth=auth, store=studio.variation_program_store, runs=studio.run_store,
                request=request, components=components, preview=preview, program=program,
                preview_request=preview_request,
            )
        finally:
            event.remove(OutboxEvent, "before_insert", _outbox_sequence)
            await engine.dispose()


def _members(value):
    return sorted(value["members"], key=lambda member: (member["stage_id"], member["slot_index"] or -1))


async def test_sql_preview_and_combination_hydrate_canonical_members(sql_style):
    h = sql_style
    preview_id = h.request["source_preview_id"]
    combination_id = h.request["source_combination_id"]
    async with h.factory() as session:
        original = await session.scalar(select(VariationCombinationComponentMemberRecord).where(
            VariationCombinationComponentMemberRecord.combination_id == combination_id,
        ))
        assert original.slot_index == -1
        original.label_snapshot = "保存時の庭園ラベル"
        original.score_json = {"score": 2.5, "weight": 1.0, "reason": "固定Snapshot"}
        session.add(VariationCombinationComponentMemberRecord(
            workspace_id=h.scope.workspace_id, project_id=h.scope.project_id,
            combination_id=combination_id, stage_id="slot-member", role_id="background",
            scope_kind="slot", slot_index=0, component_id=original.component_id,
            component_revision_id=original.component_revision_id,
            component_checksum=original.component_checksum,
            namespace_path_snapshot="background/sql/saved-slot", label_snapshot="保存したslot",
            selection_mode="fixed", score_json={"score": 3.25},
        ))
        row = await session.get(VariationCombinationRecord, combination_id)
        plan = deepcopy(row.compiled_plan_json)
        slot_pin = {**plan["members"][0], "stage_id": "slot-member", "slot_index": 0}
        plan["members"] = [slot_pin, *plan["members"]]
        row.compiled_plan_json = plan
        await session.commit()
    preview = await h.store.get_preview(h.scope, preview_id)
    combination = await h.store.get_combination(h.scope, preview_id, combination_id)
    listed = await h.store.list_combination_component_members(h.scope, combination_id)
    assert len(preview["combinations"]) == 1
    assert len(preview["combinations"][0].get("members", [])) == 2
    for members in (preview["combinations"][0]["members"], combination["members"], listed):
        assert [member["stage_id"] for member in members] == ["slot-member", "background"]
    assert _members(preview["combinations"][0]) == _members(combination) == _members({"members": listed})
    scene, slot = _members(combination)
    assert scene["slot_index"] is None
    assert scene["namespace_path"] == "background/sql/garden"
    assert scene["label"] == "保存時の庭園ラベル"
    assert scene["score"] == {"score": 2.5, "weight": 1.0, "reason": "固定Snapshot"}
    assert scene["role_id"] == "background"
    assert scene["mode"] == scene["selection_mode"] == "fixed"
    assert scene["locked"] is True
    assert scene["component_id"] == h.components[0]["component_id"]
    assert scene["component_revision_id"] == h.components[0]["latest_revision_id"]
    assert len(scene["component_checksum"]) == 64
    assert slot["slot_index"] == 0
    assert slot["namespace_path"] == "background/sql/saved-slot"
    assert slot["label"] == "保存したslot"
    assert slot["score"] == 3.25
    for method, args in (
        (h.store.get_preview, (preview_id,)),
        (h.store.get_combination, (preview_id, combination_id)),
        (h.store.list_combination_component_members, (combination_id,)),
    ):
        with pytest.raises(PromptProgramNotFound):
            await method(h.foreign, *args)


async def test_sql_style_http_persists_four_worker_valid_runs_and_source_members(sql_style):
    h = sql_style
    source_before = await h.store.get_combination(
        h.scope, h.request["source_preview_id"], h.request["source_combination_id"],
    )
    program_id = h.program["program_id"]
    program_before = await h.store.get_program(h.scope, program_id)
    response = await h.client.post(BASE, json=h.request)
    assert response.status_code == 201, response.text
    comparison = response.json()
    assert len(comparison["cells"]) == 4
    async with h.factory() as session:
        assert await session.scalar(select(func.count()).select_from(Run)) == 0
        assert (await session.execute(text("SELECT count(*) FROM variation_style_comparisons"))).scalar_one() == 1
    # 新しいrepository instanceでplanを読み、process-local fakeではないことを検証する。
    plan = await PostgresStyleComparisonStore(h.factory).get(h.scope, comparison["comparison_id"])
    assert len(plan["cells"]) == 4
    public_preview = await h.client.get(f"/api/v1/variation-program-previews/{plan['derived_preview_id']}")
    assert public_preview.status_code == 200, public_preview.text
    for combination in public_preview.json()["combinations"]:
        assert len(combination["members"]) == 2
        assert all(not {"workspace_id", "project_id", "principal_id"} & member.keys() for member in combination["members"])
    submit = {"cell_ids": [cell["cell_id"] for cell in comparison["cells"]], "idempotency_key": "style-sql-submit"}
    response = await h.client.post(f"{BASE}/{comparison['comparison_id']}/submit", json=submit)
    assert response.status_code == 202, response.text
    submitted = response.json()
    assert (await h.client.post(f"{BASE}/{comparison['comparison_id']}/submit", json=submit)).json() == submitted
    assert (await h.client.get(f"{BASE}/{comparison['comparison_id']}")).json() == submitted
    async with h.factory() as session:
        rows = (await session.scalars(select(Run))).all()
        assert len(rows) == 4
        persisted = {row.id: row.request_json for row in rows}
    seen = set()
    for cell in submitted["cells"]:
        run_id = cell["attempts"][0]["run_id"]
        request = persisted[run_id]
        lineage = _variation_lineage(request)
        validate_style_execution(request, lineage)
        assert lineage["style_comparison"]["canonical_request_checksum"] == digest({
            key: value for key, value in request.items() if key != "variation_lineage"
        })
        style = [member for member in lineage["members"] if member["role_id"] == "style"]
        assert len(style) == 1
        assert style[0]["component_id"] == cell["style_component_id"]
        assert style[0]["component_revision_id"] == cell["style_revision_id"]
        assert len(style[0]["component_checksum"]) == 64
        assert style[0]["slot_index"] is None
        assert style[0]["namespace_path"].startswith("style/sql/")
        background = [member for member in lineage["members"] if member["role_id"] == "background"]
        assert len(background) == 1
        for key in ("component_id", "component_revision_id", "component_checksum", "namespace_path", "slot_index"):
            assert background[0][key] == source_before["members"][0][key]
        assert request["seed"] == int(cell["image_seed"])
        assert "flower garden" in request["prompt"]
        seen.add((style[0]["component_revision_id"], request["seed"]))
    assert seen == {(row["latest_revision_id"], seed) for row in h.components[1:] for seed in (0, 1)}
    assert await h.store.get_combination(h.scope, h.request["source_preview_id"], h.request["source_combination_id"]) == source_before
    assert await h.store.get_program(h.scope, program_id) == program_before
    # 同一principal/workspaceでも別Projectから比較・元Previewを取得/submitできない。
    h.auth.scope = h.foreign
    assert (await h.client.get(BASE)).json() == []
    assert (await h.client.get(f"{BASE}/{comparison['comparison_id']}")).status_code == 404
    assert (await h.client.post(BASE, json=h.request)).status_code == 404
    assert (await h.client.post(f"{BASE}/{comparison['comparison_id']}/submit", json=submit)).status_code == 404
    assert (await h.client.get(f"/api/v1/variation-program-previews/{h.request['source_preview_id']}")).status_code == 404
    async with h.factory() as session:
        assert await session.scalar(select(func.count()).select_from(Run)) == 4


async def test_sql_existing_program_submit_preserves_worker_lineage(sql_style):
    h = sql_style
    # 通常submitの既存空slot制約を避け、Character対応済みmodelで有効な入力を使う。
    character = await h.client.post("/api/v1/variation-components", json={
        "role_id": "character", "namespace_path": "character/sql/artist", "label": "画家",
        "template_source": "an artist", "default_category": "positive",
        "metadata": {"kind": "character"}, "idempotency_key": "style-sql-character",
    })
    assert character.status_code == 201, character.text
    catalog = (await h.client.get("/api/v1/image-generation/catalog")).json()
    selection = next(row for row in catalog["selections"] if row.get("provider_family") == "novelai" and "4.5" in str(row))
    preview_request = deepcopy(h.preview_request)
    preview_request["idempotency_key"] = "ordinary-program-sql-preview"
    preview_request["stage_overrides"].append({
        "stage_id": "character", "slot_index": 0, "mode": "fixed",
        "fixed_component_revision_id": character.json()["latest_revision_id"],
    })
    preview_request["image_request"] = {
        "prompt": "a quiet garden", "seed": 0,
        "image_model_selection_id": selection["image_model_selection_id"],
        "size_preset_id": "normal_square",
        "generation_settings": {"steps": 28, "scale": 5.0},
    }
    preview_response = await h.client.post("/api/v1/variation-program-previews", json=preview_request)
    assert preview_response.status_code == 201, preview_response.text
    preview = preview_response.json()
    preview_id, combination_id = preview["preview_id"], preview["combinations"][0]["combination_id"]
    source = await h.store.get_combination(
        h.scope, preview_id, combination_id,
    )
    response = await h.client.post(
        f"/api/v1/variation-program-previews/{preview_id}/submit",
        json={
            "combination_ids": [combination_id],
            "idempotency_key": "ordinary-program-sql-submit",
        },
    )
    assert response.status_code == 202, response.text
    async with h.factory() as session:
        rows = (await session.scalars(select(Run))).all()
        assert len(rows) == 1
        request = rows[0].request_json
    lineage = _variation_lineage(request)
    assert lineage.get("style_comparison") is None
    assert len(lineage["members"]) == 2
    member = next(row for row in lineage["members"] if row["role_id"] == "background")
    source_member = next(row for row in source["members"] if row["role_id"] == "background")
    assert member["role_id"] == "background"
    assert member["slot_index"] is None
    assert member["namespace_path"] == "background/sql/garden"
    for key in ("component_id", "component_revision_id", "component_checksum", "label"):
        assert member[key] == source_member[key]
    character_member = next(row for row in lineage["members"] if row["role_id"] == "character")
    assert character_member["slot_index"] == 0
    assert character_member["component_revision_id"] == character.json()["latest_revision_id"]
    assert "flower garden" in request["prompt"]
