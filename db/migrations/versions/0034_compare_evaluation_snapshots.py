"""Add durable Compare source snapshots and winner receipts.

Compare/Evaluation is an append-oriented projection over immutable Gallery
sources.  The migration deliberately stores both a JSONB aggregate snapshot
and normalized source rows: the aggregate is the restart-safe API payload,
while the normalized rows make scope/checksum inspection possible without
trusting a mutable Gallery projection.  Existing Evaluation/ContactSheet rows
are preserved through nullable columns and an empty-array default.

The migration is PostgreSQL-only and uses ``IF NOT EXISTS``/catalog guards so
an interrupted upgrade can be resumed safely.  Compare viewport state is
client-local and has no database column here.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0034_compare_evaluation_snapshots"
down_revision: str | None = "0033_minimax_h3_v2_remote_video"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Compare/Evaluation snapshot migration requires PostgreSQL 16")
    return bind


def _table_exists(bind: sa.Connection, name: str) -> bool:
    try:
        return bool(sa.inspect(bind).has_table(name))
    except sa.exc.NoInspectionAvailable:
        # Alembic's offline ``--sql`` mode uses a mock connection with no
        # catalog inspector.  Rendering the guarded CREATE path is the safe
        # deterministic fallback; online upgrades still use checkfirst.
        return False


def _add_constraint(table: str, name: str, expression: str) -> None:
    # Constraint names are fixed migration identifiers, not user input.
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = "
        f"'{name}'" 
        " AND conrelid = "
        f"format('%I.%I', current_schema(), '{table}')::regclass) THEN "
        f"ALTER TABLE {table} ADD CONSTRAINT {name} CHECK ({expression}); "
        "END IF; END $$"
    )


def _drop_constraint(table: str, name: str) -> None:
    op.execute(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {name}")


def _add_evaluation_columns() -> None:
    op.execute(
        "ALTER TABLE evaluations "
        "ADD COLUMN IF NOT EXISTS source_snapshot_json JSONB, "
        "ADD COLUMN IF NOT EXISTS source_snapshots_json JSONB NOT NULL DEFAULT '[]'::jsonb, "
        "ADD COLUMN IF NOT EXISTS compare_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS contact_sheet_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS winner_gallery_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS comparison_checksum VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS expected_comparison_checksum VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS receipt_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(256), "
        "ADD COLUMN IF NOT EXISTS request_digest VARCHAR(64)"
    )
    # A partially applied DDL statement may have left the column nullable;
    # normalize legacy NULLs before restoring the invariant.
    op.execute("UPDATE evaluations SET source_snapshots_json = '[]'::jsonb WHERE source_snapshots_json IS NULL")
    op.execute("ALTER TABLE evaluations ALTER COLUMN source_snapshots_json SET DEFAULT '[]'::jsonb")
    op.execute("ALTER TABLE evaluations ALTER COLUMN source_snapshots_json SET NOT NULL")
    _add_constraint("evaluations", "ck_evaluation_source_snapshot_object", "source_snapshot_json IS NULL OR jsonb_typeof(source_snapshot_json) = 'object'")
    _add_constraint("evaluations", "ck_evaluation_source_snapshots_array", "jsonb_typeof(source_snapshots_json) = 'array'")
    _add_constraint("evaluations", "ck_evaluation_comparison_checksum", "comparison_checksum IS NULL OR comparison_checksum ~ '^[a-f0-9]{64}$'")
    _add_constraint("evaluations", "ck_evaluation_expected_comparison_checksum", "expected_comparison_checksum IS NULL OR expected_comparison_checksum ~ '^[a-f0-9]{64}$'")
    _add_constraint("evaluations", "ck_evaluation_request_digest", "request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'")
    _add_constraint("evaluations", "ck_evaluation_expected_checksum_match", "comparison_checksum IS NULL OR expected_comparison_checksum IS NULL OR comparison_checksum = expected_comparison_checksum")
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_evaluations_compare_scope_created "
        "ON evaluations (workspace_id, project_id, compare_id, created_at)"
    )


def _create_comparison_sets(bind: sa.Connection) -> None:
    if not _table_exists(bind, "comparison_sets"):
        op.create_table(
            "comparison_sets",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("workspace_id", sa.String(length=64), nullable=False),
            sa.Column("project_id", sa.String(length=64), nullable=False),
            sa.Column("gallery_ids_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("source_snapshots_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("group_by", sa.String(length=32), nullable=False, server_default="pattern"),
            sa.Column("comparison_checksum", sa.String(length=64), nullable=False),
            sa.Column("contact_sheet_id", sa.String(length=64), nullable=True),
            sa.Column("winner_gallery_id", sa.String(length=64), nullable=True),
            sa.Column("winner_source_snapshot_json", JSONB(), nullable=True),
            sa.Column("immutable", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_comparison_set_scope_id"),
            sa.CheckConstraint("jsonb_typeof(gallery_ids_json) = 'array' AND jsonb_array_length(gallery_ids_json) >= 2", name="ck_comparison_set_gallery_ids"),
            sa.CheckConstraint("jsonb_typeof(source_snapshots_json) = 'array' AND jsonb_array_length(source_snapshots_json) >= 2", name="ck_comparison_set_source_snapshots"),
            sa.CheckConstraint("group_by IN ('pattern','seed','stage')", name="ck_comparison_set_group_by"),
            sa.CheckConstraint("comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_set_checksum"),
            sa.CheckConstraint("immutable = TRUE", name="ck_comparison_set_immutable"),
            sa.CheckConstraint("winner_gallery_id IS NULL OR winner_gallery_id ~ '^gal_[A-Za-z0-9_-]{8,160}$'", name="ck_comparison_set_winner_gallery"),
            sa.CheckConstraint("winner_source_snapshot_json IS NULL OR jsonb_typeof(winner_source_snapshot_json) = 'object'", name="ck_comparison_set_winner_snapshot"),
        )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comparison_sets_scope_created "
        "ON comparison_sets (workspace_id, project_id, created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comparison_sets_scope_checksum "
        "ON comparison_sets (workspace_id, project_id, comparison_checksum)"
    )


def _create_comparison_snapshots(bind: sa.Connection) -> None:
    if not _table_exists(bind, "comparison_source_snapshots"):
        op.create_table(
            "comparison_source_snapshots",
            sa.Column("compare_id", sa.String(length=64), nullable=False),
            sa.Column("ordinal", sa.SmallInteger(), nullable=False),
            sa.Column("workspace_id", sa.String(length=64), nullable=False),
            sa.Column("project_id", sa.String(length=64), nullable=False),
            sa.Column("source_type", sa.String(length=32), nullable=False),
            sa.Column("source_id", sa.String(length=64), nullable=False),
            sa.Column("gallery_id", sa.String(length=64), nullable=True),
            sa.Column("checksum", sa.String(length=64), nullable=False),
            sa.Column("backing_asset_id", sa.String(length=64), nullable=True),
            sa.Column("backing_asset_checksum", sa.String(length=64), nullable=True),
            sa.Column("output_version_id", sa.String(length=64), nullable=True),
            sa.Column("pipeline_output_id", sa.String(length=64), nullable=True),
            sa.Column("run_id", sa.String(length=64), nullable=True),
            sa.Column("stage_id", sa.String(length=64), nullable=True),
            sa.Column("stage_index", sa.SmallInteger(), nullable=True),
            sa.Column("manifest_id", sa.String(length=64), nullable=True),
            sa.Column("pattern_version_id", sa.String(length=64), nullable=True),
            sa.Column("immutable", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["workspace_id", "project_id", "compare_id"], ["comparison_sets.workspace_id", "comparison_sets.project_id", "comparison_sets.id"], ondelete="CASCADE", name="fk_comparison_snapshot_set"),
            sa.PrimaryKeyConstraint("compare_id", "ordinal"),
            sa.UniqueConstraint("workspace_id", "project_id", "compare_id", "ordinal", name="uq_comparison_snapshot_scope_ordinal"),
            sa.CheckConstraint("ordinal >= 0 AND ordinal < 256", name="ck_comparison_snapshot_ordinal"),
            sa.CheckConstraint("source_type IN ('asset','output_version','stage','pattern_version')", name="ck_comparison_snapshot_source_type"),
            sa.CheckConstraint("gallery_id IS NULL OR gallery_id ~ '^gal_[A-Za-z0-9_-]{8,160}$'", name="ck_comparison_snapshot_gallery_id"),
            sa.CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_snapshot_checksum"),
            sa.CheckConstraint("backing_asset_checksum IS NULL OR backing_asset_checksum ~ '^[a-f0-9]{64}$'", name="ck_comparison_snapshot_backing_checksum"),
            sa.CheckConstraint("(backing_asset_id IS NULL) = (backing_asset_checksum IS NULL)", name="ck_comparison_snapshot_backing_pair"),
            sa.CheckConstraint("immutable = TRUE", name="ck_comparison_snapshot_immutable"),
        )
    else:
        # Resume-safe additive columns for a table created by an interrupted
        # rollout before the pipeline intermediate fields were introduced.
        op.execute("ALTER TABLE comparison_source_snapshots ADD COLUMN IF NOT EXISTS pipeline_output_id VARCHAR(64)")
        op.execute("ALTER TABLE comparison_source_snapshots ADD COLUMN IF NOT EXISTS stage_index SMALLINT")
        op.execute("ALTER TABLE comparison_source_snapshots ADD COLUMN IF NOT EXISTS gallery_id VARCHAR(64)")
        _add_constraint("comparison_source_snapshots", "ck_comparison_snapshot_gallery_id", "gallery_id IS NULL OR gallery_id ~ '^gal_[A-Za-z0-9_-]{8,160}$'")
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comparison_snapshots_scope_source "
        "ON comparison_source_snapshots (workspace_id, project_id, source_type, source_id)"
    )


def _create_receipts(bind: sa.Connection) -> None:
    if not _table_exists(bind, "comparison_winner_receipts"):
        op.create_table(
            "comparison_winner_receipts",
            sa.Column("id", sa.String(length=64), nullable=False),
            sa.Column("workspace_id", sa.String(length=64), nullable=False),
            sa.Column("project_id", sa.String(length=64), nullable=False),
            sa.Column("compare_id", sa.String(length=64), nullable=False),
            sa.Column("evaluator_principal_id", sa.String(length=64), nullable=False),
            sa.Column("gallery_ids_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("source_snapshots_json", JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
            sa.Column("comparison_checksum", sa.String(length=64), nullable=False),
            sa.Column("expected_comparison_checksum", sa.String(length=64), nullable=False),
            sa.Column("winner_gallery_id", sa.String(length=64), nullable=False),
            sa.Column("winner_checksum", sa.String(length=64), nullable=True),
            sa.Column("winner_source_snapshot_json", JSONB(), nullable=False),
            sa.Column("evaluation_id", sa.String(length=64), nullable=True),
            sa.Column("contact_sheet_id", sa.String(length=64), nullable=True),
            sa.Column("idempotency_key", sa.String(length=256), nullable=False),
            sa.Column("request_digest", sa.String(length=64), nullable=False),
            sa.Column("decision_sequence", sa.Integer(), nullable=False, server_default="1"),
            sa.Column("immutable", sa.Boolean(), nullable=False, server_default=sa.text("true")),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
            sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
            sa.ForeignKeyConstraint(["workspace_id", "project_id", "compare_id"], ["comparison_sets.workspace_id", "comparison_sets.project_id", "comparison_sets.id"], ondelete="RESTRICT", name="fk_compare_receipt_set"),
            sa.ForeignKeyConstraint(["evaluator_principal_id"], ["principals.id"], ondelete="RESTRICT"),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_compare_receipt_scope_id"),
            sa.UniqueConstraint("workspace_id", "project_id", "idempotency_key", name="uq_compare_receipt_idempotency"),
            sa.UniqueConstraint("workspace_id", "project_id", "compare_id", "decision_sequence", name="uq_compare_receipt_sequence"),
            sa.CheckConstraint("jsonb_typeof(gallery_ids_json) = 'array'", name="ck_compare_receipt_gallery_ids"),
            sa.CheckConstraint("jsonb_typeof(source_snapshots_json) = 'array'", name="ck_compare_receipt_source_snapshots"),
            sa.CheckConstraint("jsonb_typeof(winner_source_snapshot_json) = 'object'", name="ck_compare_receipt_winner_snapshot"),
            sa.CheckConstraint("comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_checksum"),
            sa.CheckConstraint("expected_comparison_checksum ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_expected_checksum"),
            sa.CheckConstraint("winner_checksum IS NULL OR winner_checksum ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_winner_checksum"),
            sa.CheckConstraint("comparison_checksum = expected_comparison_checksum", name="ck_compare_receipt_checksum_match"),
            sa.CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_compare_receipt_request_digest"),
            sa.CheckConstraint("decision_sequence >= 1", name="ck_compare_receipt_sequence"),
            sa.CheckConstraint("immutable = TRUE", name="ck_compare_receipt_immutable"),
        )
    else:
        # A crash after table creation but before all columns were added is a
        # recoverable migration state; preserve existing rows and add only the
        # additive nullable column.
        op.execute("ALTER TABLE comparison_winner_receipts ADD COLUMN IF NOT EXISTS winner_checksum VARCHAR(64)")
        op.execute("ALTER TABLE comparison_winner_receipts ADD COLUMN IF NOT EXISTS decision_sequence INTEGER NOT NULL DEFAULT 1")
        _add_constraint("comparison_winner_receipts", "ck_compare_receipt_sequence", "decision_sequence >= 1")
        op.execute("CREATE UNIQUE INDEX IF NOT EXISTS uq_compare_receipt_sequence ON comparison_winner_receipts (workspace_id, project_id, compare_id, decision_sequence)")
        _add_constraint("comparison_winner_receipts", "ck_compare_receipt_winner_checksum", "winner_checksum IS NULL OR winner_checksum ~ '^[a-f0-9]{64}$'")
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_compare_receipts_scope_created "
        "ON comparison_winner_receipts (workspace_id, project_id, created_at)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_compare_receipts_scope_compare "
        "ON comparison_winner_receipts (workspace_id, project_id, compare_id, created_at)"
    )


def _add_contact_sheet_link() -> None:
    op.execute("ALTER TABLE contact_sheets ADD COLUMN IF NOT EXISTS compare_id VARCHAR(64)")
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_contact_sheet_compare' "
        "AND conrelid = format('%I.%I', current_schema(), 'contact_sheets')::regclass) THEN "
        "ALTER TABLE contact_sheets ADD CONSTRAINT fk_contact_sheet_compare "
        "FOREIGN KEY (workspace_id, project_id, compare_id) "
        "REFERENCES comparison_sets (workspace_id, project_id, id) ON DELETE SET NULL; "
        "END IF; END $$"
    )


def upgrade() -> None:
    bind = _require_postgres()
    _add_evaluation_columns()
    _create_comparison_sets(bind)
    _create_comparison_snapshots(bind)
    _create_receipts(bind)
    _add_contact_sheet_link()


def downgrade() -> None:
    _require_postgres()
    op.execute("ALTER TABLE contact_sheets DROP CONSTRAINT IF EXISTS fk_contact_sheet_compare")
    op.execute("ALTER TABLE contact_sheets DROP COLUMN IF EXISTS compare_id")
    op.execute("DROP INDEX IF EXISTS ix_compare_receipts_scope_compare")
    op.execute("DROP INDEX IF EXISTS ix_compare_receipts_scope_created")
    op.execute("DROP INDEX IF EXISTS ix_comparison_snapshots_scope_source")
    op.execute("DROP INDEX IF EXISTS ix_comparison_sets_scope_checksum")
    op.execute("DROP INDEX IF EXISTS ix_comparison_sets_scope_created")
    op.execute("DROP INDEX IF EXISTS ix_evaluations_compare_scope_created")
    op.execute("DROP TABLE IF EXISTS comparison_winner_receipts")
    op.execute("DROP TABLE IF EXISTS comparison_source_snapshots")
    op.execute("DROP TABLE IF EXISTS comparison_sets")
    for name in (
        "ck_evaluation_expected_checksum_match",
        "ck_evaluation_request_digest",
        "ck_evaluation_expected_comparison_checksum",
        "ck_evaluation_comparison_checksum",
        "ck_evaluation_source_snapshots_array",
        "ck_evaluation_source_snapshot_object",
    ):
        _drop_constraint("evaluations", name)
    for column in (
        "request_digest",
        "idempotency_key",
        "receipt_id",
        "expected_comparison_checksum",
        "comparison_checksum",
        "winner_gallery_id",
        "contact_sheet_id",
        "compare_id",
        "source_snapshots_json",
        "source_snapshot_json",
    ):
        op.execute(f"ALTER TABLE evaluations DROP COLUMN IF EXISTS {column}")
