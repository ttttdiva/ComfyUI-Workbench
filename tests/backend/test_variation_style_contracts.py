"""公開Style契約、HTTP権限境界、PostgreSQL DDLのオフライン検査。"""
from importlib import import_module
from io import StringIO
import json
from pathlib import Path

from alembic.migration import MigrationContext
from alembic.operations import Operations
from fastapi import FastAPI
import httpx
import pytest

from apps.api.variation_style_routes import BASE, create_variation_style_router
from generation_studio.domain import MembershipRole
from generation_studio import variation_style as contract
from tests.backend.test_variation_style_bridge import integrated  # noqa: F401


@pytest.mark.parametrize('model,name', [
    ('StyleBinding', 'binding'), ('StyleComparisonCreate', 'comparison-create'),
    ('StyleLineage', 'lineage'), ('StyleSubmit', 'submit'), ('StyleProgramEnable', 'program-enable'),
])
def test_json_schema_matches_current_domain(model, name):
    root = Path(__file__).resolve().parents[2]
    schema = json.loads((root / f'packages/contracts/json-schema/variation-style-{name}.schema.json').read_text())
    schema.pop('$schema'); schema.pop('$id')
    assert schema == getattr(contract, model).model_json_schema()


async def test_http_roundtrip_public_allowlist_and_readonly_guard(integrated):
    h = integrated
    scope = h.scope
    app = FastAPI()
    app.include_router(create_variation_style_router(
        program_store=h.store, preset_store=None, run_store=None, auth_dependency=lambda: scope,
        prepare=None, enqueue=None, lookup=None, selection=None, project_job=None, service=h.service))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url='http://test') as client:
        created = await client.post(BASE, json=h.request().model_dump(mode='json'))
        assert created.status_code == 201, created.text
        cid = created.json()['comparison_id']
        assert created.json()['image_seeds'] == ['0', '9223372036854775807']
        for cell in created.json()['cells']:
            assert not {'canonical_request', 'semantic_request', 'variation_lineage', 'run_key', 'reference_pins'} & set(cell)
        assert (await client.get(f'{BASE}/{cid}')).json() == created.json()
        assert (await client.get(BASE)).json()[0]['cell_count'] == 4
        assert not h.calls
        malformed = h.request().model_dump(mode='json')
        malformed['image_seeds'] = ['9007199254740993', '9223372036854775808']
        assert (await client.post(BASE, json=malformed)).status_code == 422
        scope = h.scope.model_copy(update={'role': MembershipRole.VIEWER})
        denied = await client.post(BASE, json=h.request().model_dump(mode='json'))
        assert denied.status_code == 403
        assert not h.calls


def test_postgresql_migration_offline_sql(monkeypatch):
    migration = import_module('db.migrations.versions.0046_variation_style_comparison')
    stream = StringIO()
    context = MigrationContext.configure(dialect_name='postgresql', opts={'as_sql': True, 'output_buffer': stream})
    monkeypatch.setattr(migration, 'op', Operations(context))
    migration.upgrade()
    sql = stream.getvalue()
    assert sql.count('CREATE TABLE variation_style_') == 4
    assert 'FOR UPDATE' not in sql  # row locking belongs to the store, not DDL
    assert 'REFERENCES runs(workspace_id,project_id,id)' in sql
    assert 'REFERENCES variation_prompt_component_revisions(workspace_id,project_id,id)' in sql
    assert 'principal_id,idempotency_key' in sql
    assert 'DROP TABLE' not in sql
    assert migration.down_revision == '0045_transfer_scope_indexes'
