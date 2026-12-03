"""Durable Japanese/English MiniMax H3 prompt editor lineage."""

from collections.abc import Sequence

from alembic import op


revision: str = "0014_h3_bilingual_prompt_editor"
down_revision: str | None = "0013_worker_heartbeat"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 bilingual prompt migration requires PostgreSQL 16")
    # Typed H3 content remains canonical.  The prompt pair is a review/execution
    # projection and is stored as a JSON snapshot so old 0007 rows continue to
    # hydrate without inventing a Japanese translation.
    op.execute("ALTER TABLE h3_plan_jobs ADD COLUMN IF NOT EXISTS edit_instruction_ja TEXT")
    op.execute("ALTER TABLE h3_plan_jobs ADD COLUMN IF NOT EXISTS base_revision_id VARCHAR(64)")
    op.execute("ALTER TABLE h3_plans ADD COLUMN IF NOT EXISTS prompt_pair_json JSONB")
    op.execute("ALTER TABLE h3_plans ADD COLUMN IF NOT EXISTS last_edit_instruction_ja TEXT")
    op.execute("ALTER TABLE h3_plans ADD COLUMN IF NOT EXISTS change_summary_ja JSONB NOT NULL DEFAULT '[]'::jsonb")
    op.execute("ALTER TABLE h3_revisions ADD COLUMN IF NOT EXISTS prompt_pair_json JSONB")
    op.execute("ALTER TABLE h3_revisions ADD COLUMN IF NOT EXISTS edit_instruction_ja TEXT")
    op.execute("ALTER TABLE h3_revisions ADD COLUMN IF NOT EXISTS change_summary_ja JSONB NOT NULL DEFAULT '[]'::jsonb")
    op.execute(
        """CREATE INDEX IF NOT EXISTS ix_h3_revisions_prompt_pair_scope
        ON h3_revisions (workspace_id, project_id, plan_id, revision DESC)"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 bilingual prompt migration requires PostgreSQL 16")
    op.execute("DROP INDEX IF EXISTS ix_h3_revisions_prompt_pair_scope")
    op.execute("ALTER TABLE h3_revisions DROP COLUMN IF EXISTS change_summary_ja, DROP COLUMN IF EXISTS edit_instruction_ja, DROP COLUMN IF EXISTS prompt_pair_json")
    op.execute("ALTER TABLE h3_plans DROP COLUMN IF EXISTS change_summary_ja, DROP COLUMN IF EXISTS last_edit_instruction_ja, DROP COLUMN IF EXISTS prompt_pair_json")
    op.execute("ALTER TABLE h3_plan_jobs DROP COLUMN IF EXISTS base_revision_id, DROP COLUMN IF EXISTS edit_instruction_ja")
