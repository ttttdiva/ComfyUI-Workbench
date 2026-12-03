"""Add immutable PromptDraft revision pins to H3 lineage.

The columns are intentionally nullable and are never backfilled.  Existing
standalone H3 rows remain usable; historical linked rows without a pin are
read-only until a caller creates a fresh explicitly linked plan.
"""

from alembic import op
import sqlalchemy as sa


revision = "0029_h3_prompt_draft_revision_pin"
down_revision = "0028_prompt_draft_labels"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "h3_plans",
        sa.Column("prompt_draft_revision_id", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "h3_plans",
        sa.Column("prompt_draft_revision_checksum", sa.String(length=64), nullable=True),
    )
    op.create_check_constraint(
        "ck_h3_plan_prompt_draft_revision_pin_pair",
        "h3_plans",
        "(prompt_draft_revision_id IS NULL) = (prompt_draft_revision_checksum IS NULL)",
    )
    op.create_check_constraint(
        "ck_h3_plan_prompt_draft_revision_checksum",
        "h3_plans",
        "prompt_draft_revision_checksum IS NULL OR prompt_draft_revision_checksum ~ '^[a-f0-9]{64}$'",
    )
    op.create_foreign_key(
        "fk_h3_plan_prompt_draft_revision",
        "h3_plans",
        "llm_prompt_revisions",
        ["workspace_id", "project_id", "prompt_draft_revision_id"],
        ["workspace_id", "project_id", "id"],
        ondelete="RESTRICT",
    )
    op.add_column(
        "h3_plan_jobs",
        sa.Column("prompt_draft_revision_id", sa.String(length=64), nullable=True),
    )
    op.add_column(
        "h3_plan_jobs",
        sa.Column("prompt_draft_revision_checksum", sa.String(length=64), nullable=True),
    )
    op.create_check_constraint(
        "ck_h3_job_prompt_draft_revision_pin_pair",
        "h3_plan_jobs",
        "(prompt_draft_revision_id IS NULL) = (prompt_draft_revision_checksum IS NULL)",
    )
    op.create_check_constraint(
        "ck_h3_job_prompt_draft_revision_checksum",
        "h3_plan_jobs",
        "prompt_draft_revision_checksum IS NULL OR prompt_draft_revision_checksum ~ '^[a-f0-9]{64}$'",
    )
    op.create_foreign_key(
        "fk_h3_job_prompt_draft_revision",
        "h3_plan_jobs",
        "llm_prompt_revisions",
        ["workspace_id", "project_id", "prompt_draft_revision_id"],
        ["workspace_id", "project_id", "id"],
        ondelete="RESTRICT",
    )


def downgrade() -> None:
    op.drop_constraint("fk_h3_job_prompt_draft_revision", "h3_plan_jobs", type_="foreignkey")
    op.drop_constraint("ck_h3_job_prompt_draft_revision_checksum", "h3_plan_jobs", type_="check")
    op.drop_constraint("ck_h3_job_prompt_draft_revision_pin_pair", "h3_plan_jobs", type_="check")
    op.drop_column("h3_plan_jobs", "prompt_draft_revision_checksum")
    op.drop_column("h3_plan_jobs", "prompt_draft_revision_id")
    op.drop_constraint("fk_h3_plan_prompt_draft_revision", "h3_plans", type_="foreignkey")
    op.drop_constraint("ck_h3_plan_prompt_draft_revision_checksum", "h3_plans", type_="check")
    op.drop_constraint("ck_h3_plan_prompt_draft_revision_pin_pair", "h3_plans", type_="check")
    op.drop_column("h3_plans", "prompt_draft_revision_checksum")
    op.drop_column("h3_plans", "prompt_draft_revision_id")
