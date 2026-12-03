"""Widen Alembic's revision column before the long 0006 identifier.

Alembic creates ``alembic_version.version_num`` as ``VARCHAR(32)`` by
default.  The canonical 0006 revision name is intentionally descriptive and
is longer than that default, so a clean PostgreSQL deployment would fail
while recording the revision even though the migration itself completed.
This bridge runs after 0005 (and therefore also on databases already stopped
at 0005) and expands the bookkeeping column before 0006 is recorded.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0005a_alembic_version_width"
down_revision: str | None = "0005_atomic_confirm_and_lineage"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Alembic version-table migration requires PostgreSQL 16")

    # Keep an operator's already-wider table untouched while making the
    # standard Alembic VARCHAR(32) table large enough for 0006.  The catalog
    # guard also makes a resumed deployment harmless.
    op.execute(
        """DO $$
        DECLARE current_width INTEGER;
        BEGIN
            SELECT character_maximum_length INTO current_width
            FROM information_schema.columns
            WHERE table_schema = current_schema()
              AND table_name = 'alembic_version'
              AND column_name = 'version_num';
            IF current_width IS NOT NULL AND current_width < 128 THEN
                ALTER TABLE alembic_version
                    ALTER COLUMN version_num TYPE VARCHAR(128);
            END IF;
        END $$"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Alembic version-table migration requires PostgreSQL 16")

    # Width expansion is backward-compatible and an operator may have
    # deliberately pre-widened this bookkeeping column beyond 128.  A
    # downgrade must therefore be a no-op rather than shrinking any operator
    # choice (or risking truncation if a longer revision is still recorded).
