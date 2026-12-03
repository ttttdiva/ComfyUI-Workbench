"""Add user-facing labels to canonical PromptDraft rows.

The Create artifact switcher uses the existing PromptDraft table as its
durable source.  A nullable column keeps old rows valid while avoiding a
parallel artifact metadata table.
"""

from alembic import op


revision = "0028_prompt_draft_labels"
down_revision = "0027_assistant_idempotency_scope"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("ALTER TABLE llm_prompt_drafts ADD COLUMN IF NOT EXISTS label VARCHAR(160)")


def downgrade() -> None:
    op.drop_column("llm_prompt_drafts", "label")

