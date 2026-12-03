from __future__ import annotations

import importlib


def test_creation_artifact_indexes_accept_fresh_metadata_indexes(monkeypatch) -> None:
    migration = importlib.import_module("db.migrations.versions.0074_runs_creation_artifact_indexes")
    statements = []
    monkeypatch.setattr(migration.op, "execute", statements.append)
    migration.upgrade()
    assert migration.down_revision == "0073_material_title_purpose"
    assert statements == [
        f"CREATE INDEX IF NOT EXISTS {name} ON runs (workspace_id, project_id, ({expression}))"
        for name, expression in migration._INDEXES
    ]
    assert [name for name, _ in migration._INDEXES] == [
        "ix_runs_creation_artifact_pin",
        "ix_runs_prompt_artifact_pin",
        "ix_runs_assistant_artifact",
    ]


def test_creation_artifact_indexes_downgrade_reverses_only_owned_indexes(monkeypatch) -> None:
    migration = importlib.import_module("db.migrations.versions.0074_runs_creation_artifact_indexes")
    calls = []
    monkeypatch.setattr(migration.op, "drop_index", lambda name, **kwargs: calls.append((name, kwargs)))
    migration.downgrade()
    assert calls == [(name, {"table_name": "runs"}) for name, _ in reversed(migration._INDEXES)]
