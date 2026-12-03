"""Normalize the open Comparison winner snapshot to SQL NULL.

The 0034 ORM column is nullable, but PostgreSQL JSONB can distinguish SQL
NULL from the JSON ``null`` literal.  Existing rows written during the first
rollout may contain the latter; normalize them before restoring the intended
object-or-NULL check constraint.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0035_compare_nullable_winner_snapshot"
down_revision: str | None = "0034_compare_evaluation_snapshots"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Compare/Evaluation snapshot migration requires PostgreSQL 16")
    op.execute(
        "UPDATE comparison_sets SET winner_source_snapshot_json = NULL "
        "WHERE winner_source_snapshot_json = 'null'::jsonb"
    )
    op.execute("ALTER TABLE comparison_sets DROP CONSTRAINT IF EXISTS ck_comparison_set_winner_snapshot")
    op.execute(
        "ALTER TABLE comparison_sets ADD CONSTRAINT ck_comparison_set_winner_snapshot "
        "CHECK (winner_source_snapshot_json IS NULL OR jsonb_typeof(winner_source_snapshot_json) = 'object')"
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Compare/Evaluation snapshot migration requires PostgreSQL 16")
    op.execute("ALTER TABLE comparison_sets DROP CONSTRAINT IF EXISTS ck_comparison_set_winner_snapshot")
    op.execute(
        "ALTER TABLE comparison_sets ADD CONSTRAINT ck_comparison_set_winner_snapshot "
        "CHECK (winner_source_snapshot_json IS NULL OR jsonb_typeof(winner_source_snapshot_json) = 'object')"
    )
