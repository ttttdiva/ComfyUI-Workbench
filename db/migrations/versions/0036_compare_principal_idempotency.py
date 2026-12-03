"""Bind Compare idempotency to the evaluator principal and persist creates.

0034/0035 introduced the Compare aggregate and winner receipts, but the first
rollout kept idempotency in the process-local Core cache (and made winner
receipt uniqueness workspace-wide).  This revision adds the durable create
request tuple and changes winner replay to the same principal/workspace/
project boundary used by every other mutation.  All DDL is additive and
catalog-guarded so a process interrupted during rollout can resume safely.
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0036_compare_principal_idempotency"
down_revision: str | None = "0035_compare_nullable_winner_snapshot"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Compare principal idempotency migration requires PostgreSQL 16")
    return bind


def _add_constraint(table: str, name: str, expression: str) -> None:
    # Catalog guards keep online upgrades resume-safe and also render cleanly
    # through Alembic's PostgreSQL offline SQL mode.  Names and expressions are
    # migration constants, never user input.
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = "
        f"'{name}' AND conrelid = format('%I.%I', current_schema(), '{table}')::regclass) THEN "
        f"ALTER TABLE {table} ADD CONSTRAINT {name} {expression}; "
        "END IF; END $$"
    )


def upgrade() -> None:
    bind = _require_postgres()

    op.execute(
        "ALTER TABLE comparison_sets "
        "ADD COLUMN IF NOT EXISTS principal_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS idempotency_key VARCHAR(256), "
        "ADD COLUMN IF NOT EXISTS request_digest VARCHAR(64)"
    )
    _add_constraint(
        "comparison_sets",
        "fk_comparison_set_principal",
        "FOREIGN KEY (principal_id) REFERENCES principals (id) ON DELETE RESTRICT",
    )
    _add_constraint(
        "comparison_sets",
        "ck_comparison_set_request_digest",
        "CHECK (request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$')",
    )
    _add_constraint(
        "comparison_sets",
        "ck_comparison_set_idempotency_pair",
        "CHECK ((idempotency_key IS NULL AND request_digest IS NULL) OR (idempotency_key IS NOT NULL AND request_digest IS NOT NULL))",
    )
    _add_constraint(
        "comparison_sets",
        "uq_comparison_set_principal_idempotency",
        "UNIQUE (principal_id, workspace_id, project_id, idempotency_key)",
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_comparison_sets_principal_idempotency "
        "ON comparison_sets (principal_id, workspace_id, project_id, idempotency_key)"
    )

    # Keep the normalized ordinal bound aligned with the public Compare
    # maxItems=1000 contract (the original 0034 check was <256).
    op.execute("ALTER TABLE comparison_source_snapshots DROP CONSTRAINT IF EXISTS ck_comparison_snapshot_ordinal")
    op.execute("ALTER TABLE comparison_source_snapshots ADD COLUMN IF NOT EXISTS pattern_version_checksum VARCHAR(64)")
    _add_constraint(
        "comparison_source_snapshots",
        "ck_comparison_snapshot_pattern_checksum",
        "CHECK (pattern_version_checksum IS NULL OR pattern_version_checksum ~ '^[a-f0-9]{64}$')",
    )
    _add_constraint(
        "comparison_source_snapshots",
        "ck_comparison_snapshot_ordinal",
        "CHECK (ordinal >= 0 AND ordinal < 1000)",
    )

    # 0034's workspace-only uniqueness prevents two principals from using the
    # same opaque/hash-projected key.  Drop it before installing the principal
    # bound constraint; the operation is safe to retry after a partial DDL.
    op.execute(
        "ALTER TABLE comparison_winner_receipts "
        "DROP CONSTRAINT IF EXISTS uq_compare_receipt_idempotency"
    )
    _add_constraint(
        "comparison_winner_receipts",
        "uq_compare_receipt_principal_idempotency",
        "UNIQUE (evaluator_principal_id, workspace_id, project_id, idempotency_key)",
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_compare_receipts_principal_idempotency "
        "ON comparison_winner_receipts (evaluator_principal_id, workspace_id, project_id, idempotency_key)"
    )


def downgrade() -> None:
    bind = _require_postgres()
    # A downgrade is only valid when no rows depend on the new durable create
    # tuple.  Never silently discard replay protection from a live database.
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM comparison_sets WHERE principal_id IS NOT NULL OR idempotency_key IS NOT NULL OR request_digest IS NOT NULL) THEN "
        "RAISE EXCEPTION 'cannot downgrade Compare principal idempotency while durable create rows exist'; "
        "END IF; END $$"
    )
    op.execute("DROP INDEX IF EXISTS ix_compare_receipts_principal_idempotency")
    op.execute("DROP INDEX IF EXISTS ix_comparison_sets_principal_idempotency")
    op.execute("ALTER TABLE comparison_winner_receipts DROP CONSTRAINT IF EXISTS uq_compare_receipt_principal_idempotency")
    _add_constraint(
        "comparison_winner_receipts",
        "uq_compare_receipt_idempotency",
        "UNIQUE (workspace_id, project_id, idempotency_key)",
    )
    op.execute("ALTER TABLE comparison_sets DROP CONSTRAINT IF EXISTS uq_comparison_set_principal_idempotency")
    op.execute("ALTER TABLE comparison_sets DROP CONSTRAINT IF EXISTS ck_comparison_set_idempotency_pair")
    op.execute("ALTER TABLE comparison_sets DROP CONSTRAINT IF EXISTS ck_comparison_set_request_digest")
    op.execute("ALTER TABLE comparison_sets DROP CONSTRAINT IF EXISTS fk_comparison_set_principal")
    op.execute("ALTER TABLE comparison_source_snapshots DROP CONSTRAINT IF EXISTS ck_comparison_snapshot_ordinal")
    _add_constraint(
        "comparison_source_snapshots",
        "ck_comparison_snapshot_ordinal",
        "CHECK (ordinal >= 0 AND ordinal < 256)",
    )
    op.execute("ALTER TABLE comparison_source_snapshots DROP CONSTRAINT IF EXISTS ck_comparison_snapshot_pattern_checksum")
    op.execute("ALTER TABLE comparison_source_snapshots DROP COLUMN IF EXISTS pattern_version_checksum")
    op.execute("ALTER TABLE comparison_sets DROP COLUMN IF EXISTS request_digest")
    op.execute("ALTER TABLE comparison_sets DROP COLUMN IF EXISTS idempotency_key")
    op.execute("ALTER TABLE comparison_sets DROP COLUMN IF EXISTS principal_id")
