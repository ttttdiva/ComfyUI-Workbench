"""Durability/fencing lineage columns for Prompt Assistant jobs and proposals."""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0004_llm_durability"
down_revision: str | None = "0003_llm_prompt_assistant"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt Assistant schema is PostgreSQL 16 only")
    # Migrations 0002/0003 use metadata.create_all, so a fresh database may
    # already contain these columns.  PostgreSQL's IF NOT EXISTS form keeps
    # upgrades from either a legacy or fresh 0003 schema idempotent.
    columns = {
        "revisions": [("idempotency_key", "VARCHAR(256)")],
        "llm_prompt_generation_jobs": [
            ("purpose", "VARCHAR(32) NOT NULL DEFAULT 'image_prompt'"), ("attempt", "INTEGER NOT NULL DEFAULT 0"),
            ("max_attempts", "INTEGER NOT NULL DEFAULT 3"), ("fencing_token", "INTEGER NOT NULL DEFAULT 0"),
            ("lease_owner", "VARCHAR(160)"), ("lease_expires_at", "TIMESTAMP WITH TIME ZONE"),
            ("heartbeat_at", "TIMESTAMP WITH TIME ZONE"), ("claimed_by", "VARCHAR(160)"),
            ("recovered_from", "VARCHAR(160)"), ("recovering", "BOOLEAN NOT NULL DEFAULT FALSE"),
            ("recovery_count", "INTEGER NOT NULL DEFAULT 0"), ("cancellation_requested_at", "TIMESTAMP WITH TIME ZONE"),
            ("last_recovered_at", "TIMESTAMP WITH TIME ZONE"),
        ],
        "llm_prompt_revisions": [
            ("asset_checksums_json", "JSONB NOT NULL DEFAULT '{}'::jsonb"), ("context_refs_json", "JSONB NOT NULL DEFAULT '[]'::jsonb"),
            ("system_instruction_version_id", "VARCHAR(64)"), ("few_shot_set_version_id", "VARCHAR(64)"),
            ("output_format_version_id", "VARCHAR(64)"), ("input_checksum", "VARCHAR(64)"), ("reuse_source_revision_id", "VARCHAR(64)"),
        ],
        "llm_workflow_proposals": [
            ("operation", "VARCHAR(16) NOT NULL DEFAULT 'generate'"), ("context_refs_json", "JSONB NOT NULL DEFAULT '[]'::jsonb"),
            ("context_checksum", "VARCHAR(64) NOT NULL DEFAULT ''"), ("prompt_revision_id", "VARCHAR(64)"),
            ("parent_revision_id", "VARCHAR(64)"), ("proposal_checksum", "VARCHAR(64)"),
        ],
    }
    for table, table_columns in columns.items():
        for name, definition in table_columns:
            op.execute(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {name} {definition}")
    # 0003 was metadata-driven and allowed legacy proposal rows without the
    # checksum column.  Backfill those rows with a deterministic semantic
    # digest assembled from the immutable proposal fields, then enforce the
    # canonical non-null invariant.  Current application-created rows use the
    # same canonical JSON digest in Python; this SQL fallback is only for
    # pre-durability rows that could not have been confirmed safely before the
    # checksum guard existed.
    op.execute(
        "UPDATE llm_workflow_proposals "
        "SET proposal_checksum = md5(concat_ws('|', id, draft_id, prompt_revision_id, workflow_version_id, render_profile_id, operation, semantic_diff_json::text, named_inputs_json::text, reference_bindings_json::text, context_refs_json::text)) "
        "|| md5(concat_ws('|', workspace_id, project_id, context_checksum)) "
        "WHERE proposal_checksum IS NULL"
    )
    op.execute("ALTER TABLE llm_workflow_proposals ALTER COLUMN proposal_checksum SET NOT NULL")
    op.execute("DO $$ BEGIN IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'uq_revision_reroll_idempotency') THEN ALTER TABLE revisions ADD CONSTRAINT uq_revision_reroll_idempotency UNIQUE (workspace_id, project_id, idempotency_key); END IF; END $$")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Prompt Assistant schema is PostgreSQL 16 only")
    op.execute("ALTER TABLE revisions DROP CONSTRAINT IF EXISTS uq_revision_reroll_idempotency")
    op.execute("ALTER TABLE revisions DROP COLUMN IF EXISTS idempotency_key")
    for name in ("proposal_checksum", "context_checksum", "parent_revision_id", "prompt_revision_id", "context_refs_json", "operation"):
        op.execute(f"ALTER TABLE llm_workflow_proposals DROP COLUMN IF EXISTS {name}")
    for name in ("reuse_source_revision_id", "input_checksum", "output_format_version_id", "few_shot_set_version_id", "system_instruction_version_id", "context_refs_json", "asset_checksums_json"):
        op.execute(f"ALTER TABLE llm_prompt_revisions DROP COLUMN IF EXISTS {name}")
    for name in ("last_recovered_at", "cancellation_requested_at", "recovery_count", "recovering", "recovered_from", "claimed_by", "heartbeat_at", "lease_expires_at", "lease_owner", "fencing_token", "max_attempts", "attempt", "purpose"):
        op.execute(f"ALTER TABLE llm_prompt_generation_jobs DROP COLUMN IF EXISTS {name}")
