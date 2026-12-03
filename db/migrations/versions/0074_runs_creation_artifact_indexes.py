"""制作物に紐づく Run を高速に検索する式インデックスを追加する。"""

from collections.abc import Sequence

from alembic import op

revision: str = "0074_runs_creation_artifact_indexes"
down_revision: str | None = "0073_material_title_purpose"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INDEXES = (
    ("ix_runs_creation_artifact_pin", "CAST(request_json['creation_artifact_pin'] ->> 'artifact_id' AS VARCHAR)"),
    ("ix_runs_prompt_artifact_pin", "CAST(request_json['prompt_pin'] ->> 'artifact_id' AS VARCHAR)"),
    ("ix_runs_assistant_artifact", "CAST(request_json ->> 'assistant_artifact_id' AS VARCHAR)"),
)


def upgrade() -> None:
    # 0001 uses current Run metadata, which already creates these indexes on
    # a fresh database. Legacy databases still need this additive revision.
    for name, expression in _INDEXES:
        op.execute(f"CREATE INDEX IF NOT EXISTS {name} ON runs (workspace_id, project_id, ({expression}))")


def downgrade() -> None:
    for name, _ in reversed(_INDEXES):
        op.drop_index(name, table_name="runs")
