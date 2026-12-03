"""Persist Core batch-item OutputVersion lineage.

The Run row is the execution authority, but the public Batch aggregate must
also expose the canonical OutputVersion after worker ingest and restart.
"""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0040_core_batch_output_version"
down_revision: str | None = "0039_core_strategy_pin"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Core batch OutputVersion migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.execute(
        "ALTER TABLE core_batch_items "
        "ADD COLUMN IF NOT EXISTS output_version_id VARCHAR(64)"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_core_batch_item_output_version' "
        "AND conrelid = 'core_batch_items'::regclass) THEN "
        "ALTER TABLE core_batch_items ADD CONSTRAINT fk_core_batch_item_output_version "
        "FOREIGN KEY (workspace_id, project_id, output_version_id) "
        "REFERENCES output_versions (workspace_id, project_id, id) ON DELETE RESTRICT; "
        "END IF; END $$"
    )


def downgrade() -> None:
    _require_postgres()
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM core_batch_items WHERE output_version_id IS NOT NULL) THEN "
        "RAISE EXCEPTION 'cannot downgrade Core batch OutputVersion lineage while rows use it'; "
        "END IF; END $$"
    )
    op.execute("ALTER TABLE core_batch_items DROP CONSTRAINT IF EXISTS fk_core_batch_item_output_version")
    op.execute("ALTER TABLE core_batch_items DROP COLUMN IF EXISTS output_version_id")
