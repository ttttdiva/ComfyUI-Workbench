"""0058 BFL receipt columnの既存schema互換契約。"""

from __future__ import annotations

from importlib import import_module
from io import StringIO
from types import SimpleNamespace

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy.dialects import postgresql

MIGRATION = import_module("db.migrations.versions.0058_bfl_image_receipt")


class _OperationDouble:
    def __init__(self, columns):
        self._bind = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"))
        self.columns = columns
        self.added = []
        self.executed = []

    def get_bind(self):
        return self._bind

    def add_column(self, table, column):
        self.added.append((table, column))

    def execute(self, statement):
        self.executed.append(statement)


def _inspector(columns):
    return SimpleNamespace(get_columns=lambda _table: columns)


def _receipt_column(*, type_, nullable=True):
    return {"name": "provider_execution_receipt", "type": type_, "nullable": nullable}


def test_upgrade_adds_only_missing_receipt_column(monkeypatch):
    operations = _OperationDouble([])
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION.sa, "inspect", lambda _bind: _inspector([]))

    MIGRATION.upgrade()

    assert len(operations.added) == 1
    table, column = operations.added[0]
    assert table == "runs"
    assert column.name == "provider_execution_receipt"
    assert isinstance(column.type, postgresql.JSONB)
    assert column.nullable is True


def test_upgrade_skips_current_orm_receipt_shape(monkeypatch):
    operations = _OperationDouble(
        [_receipt_column(type_=postgresql.JSONB(), nullable=True)]
    )
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION.sa, "inspect", lambda _bind: _inspector(operations.columns))

    MIGRATION.upgrade()

    assert operations.added == []
    assert operations.executed == []


@pytest.mark.parametrize(
    "column",
    [
        _receipt_column(type_=postgresql.JSON()),
        _receipt_column(type_=postgresql.JSONB(), nullable=False),
    ],
)
def test_upgrade_rejects_wrong_existing_receipt_shape(monkeypatch, column):
    operations = _OperationDouble([column])
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION.sa, "inspect", lambda _bind: _inspector(operations.columns))

    with pytest.raises(RuntimeError, match="incompatible existing column"):
        MIGRATION.upgrade()
    assert operations.added == []


def test_downgrade_preserves_existing_receipt_contract(monkeypatch):
    operations = _OperationDouble(
        [_receipt_column(type_=postgresql.JSONB(), nullable=True)]
    )
    monkeypatch.setattr(MIGRATION, "op", operations)
    monkeypatch.setattr(MIGRATION.sa, "inspect", lambda _bind: _inspector(operations.columns))

    MIGRATION.downgrade()

    assert operations.added == []
    assert operations.executed == []


def test_offline_upgrade_and_downgrade_render_catalog_guards(monkeypatch):
    output = StringIO()
    context = MigrationContext.configure(
        dialect_name="postgresql",
        opts={"as_sql": True, "output_buffer": output},
    )
    monkeypatch.setattr(MIGRATION, "op", Operations(context))

    MIGRATION.upgrade()
    MIGRATION.downgrade()
    sql = output.getvalue().lower()

    assert "provider_execution_receipt jsonb" in sql
    assert "actual_nullable is distinct from true" in sql
    assert "incompatible existing column runs.provider_execution_receipt" in sql
    assert "drop column provider_execution_receipt" not in sql


def test_migration_is_postgresql_only(monkeypatch):
    operations = _OperationDouble([])
    operations._bind.dialect.name = "sqlite"
    monkeypatch.setattr(MIGRATION, "op", operations)

    for operation in (MIGRATION.upgrade, MIGRATION.downgrade):
        with pytest.raises(RuntimeError, match="PostgreSQL 16"):
            operation()
