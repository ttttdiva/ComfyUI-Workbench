"""Atomic proposal confirmation and scoped lineage constraints.

This migration is PostgreSQL-only.  The 0003/0004 revisions were metadata
driven for fresh databases, so each constraint is added through an idempotent
catalog guard for upgrades from either schema shape.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0005_atomic_confirm_and_lineage"
down_revision: str | None = "0004_llm_durability"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _constraint(name: str, table: str, definition: str) -> None:
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = "
        f"'{name}') THEN ALTER TABLE {table} ADD CONSTRAINT {name} {definition}; END IF; "
        "END $$"
    )


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Generation Studio migrations require PostgreSQL 16")

    op.execute(
        "ALTER TABLE llm_prompt_generation_jobs "
        "ADD COLUMN IF NOT EXISTS provider_generation_id VARCHAR(160)"
    )
    # Core worker providers use the same opaque generation handle for a
    # targeted cancel; older 0002 databases may not have the nullable column.
    op.execute(
        "ALTER TABLE runs "
        "ADD COLUMN IF NOT EXISTS provider_generation_id VARCHAR(160)"
    )

    # Immutable revision parent/reuse lineage and deterministic revision
    # numbers are scoped by workspace/project, never by a global opaque ID.
    _constraint(
        "fk_llm_revision_parent_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, parent_revision_id) "
        "REFERENCES llm_prompt_revisions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_revision_reuse_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, reuse_source_revision_id) "
        "REFERENCES llm_prompt_revisions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "uq_llm_revision_number_scope",
        "llm_prompt_revisions",
        "UNIQUE (workspace_id, project_id, draft_id, revision)",
    )
    _constraint(
        "uq_llm_revision_scope_id",
        "llm_prompt_revisions",
        "UNIQUE (workspace_id, project_id, id)",
    )
    _constraint(
        "fk_llm_draft_current_revision_scope",
        "llm_prompt_drafts",
        "FOREIGN KEY (workspace_id, project_id, current_revision_id) "
        "REFERENCES llm_prompt_revisions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )

    _constraint(
        "fk_llm_proposal_draft_scope",
        "llm_workflow_proposals",
        "FOREIGN KEY (workspace_id, project_id, draft_id) "
        "REFERENCES llm_prompt_drafts (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_proposal_revision_scope",
        "llm_workflow_proposals",
        "FOREIGN KEY (workspace_id, project_id, prompt_revision_id) "
        "REFERENCES llm_prompt_revisions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_proposal_parent_scope",
        "llm_workflow_proposals",
        "FOREIGN KEY (workspace_id, project_id, parent_revision_id) "
        "REFERENCES llm_prompt_revisions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "uq_llm_proposal_checksum_scope",
        "llm_workflow_proposals",
        "UNIQUE (workspace_id, project_id, proposal_checksum)",
    )

    # Asset IDs on a revision are a snapshot: a revision cannot outlive or
    # silently cross the scoped system/few-shot/output records it references.
    _constraint(
        "fk_llm_revision_system_asset_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, system_instruction_version_id) "
        "REFERENCES llm_system_instructions (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_revision_few_shot_asset_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, few_shot_set_version_id) "
        "REFERENCES llm_few_shot_sets (workspace_id, project_id, id) ON DELETE RESTRICT",
    )
    _constraint(
        "fk_llm_revision_output_asset_scope",
        "llm_prompt_revisions",
        "FOREIGN KEY (workspace_id, project_id, output_format_version_id) "
        "REFERENCES llm_output_formats (workspace_id, project_id, id) ON DELETE RESTRICT",
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Generation Studio migrations require PostgreSQL 16")
    names = (
        "fk_llm_revision_parent_scope",
        "fk_llm_revision_reuse_scope",
        "uq_llm_revision_number_scope",
        "uq_llm_revision_scope_id",
        "fk_llm_draft_current_revision_scope",
        "fk_llm_proposal_draft_scope",
        "fk_llm_proposal_revision_scope",
        "fk_llm_proposal_parent_scope",
        "uq_llm_proposal_checksum_scope",
        "fk_llm_revision_system_asset_scope",
        "fk_llm_revision_few_shot_asset_scope",
        "fk_llm_revision_output_asset_scope",
    )
    for name in names:
        op.execute(f"ALTER TABLE IF EXISTS llm_prompt_revisions DROP CONSTRAINT IF EXISTS {name}")
        op.execute(f"ALTER TABLE IF EXISTS llm_prompt_drafts DROP CONSTRAINT IF EXISTS {name}")
        op.execute(f"ALTER TABLE IF EXISTS llm_workflow_proposals DROP CONSTRAINT IF EXISTS {name}")
    op.execute("ALTER TABLE IF EXISTS llm_prompt_generation_jobs DROP COLUMN IF EXISTS provider_generation_id")
    op.execute("ALTER TABLE IF EXISTS runs DROP COLUMN IF EXISTS provider_generation_id")
