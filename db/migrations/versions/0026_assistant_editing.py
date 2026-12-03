"""Durable media-aware assistant editing contract.

All additions are nullable/append-oriented.  Existing PromptDraft/Revision,
Run, and manifest rows remain valid and readable during migration.
"""

import sqlalchemy as sa
from alembic import context, op
from sqlalchemy.dialects import postgresql

revision = "0026_assistant_editing"
down_revision = "0025_body_repair"
branch_labels = None
depends_on = None


def _jsonb(name: str, *, default: str):
    return sa.Column(name, postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default=sa.text(default))


def upgrade() -> None:
    # Legacy PromptRevision remains the compatibility facade; typed creative
    # JSON/checksum/proposal lineage is additive and may be NULL for old rows.
    op.execute(
        "ALTER TABLE llm_prompt_revisions "
        "ADD COLUMN IF NOT EXISTS canonical_json JSONB, "
        "ADD COLUMN IF NOT EXISTS canonical_checksum VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS assistant_proposal_id VARCHAR(64)"
    )
    op.create_check_constraint(
        "ck_llm_revision_canonical_checksum",
        "llm_prompt_revisions",
        "canonical_checksum IS NULL OR canonical_checksum ~ '^[a-f0-9]{64}$'",
    )
    op.create_table(
        "assistant_sessions",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("workspace_id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("principal_id", sa.String(length=64), nullable=False),
        sa.Column("artifact_id", sa.String(length=64), nullable=False),
        sa.Column("started_revision_id", sa.String(length=64), nullable=False),
        sa.Column("started_revision_checksum", sa.String(length=64), nullable=False),
        sa.Column("summary", sa.Text(), nullable=False, server_default=""),
        sa.Column("summary_revision", sa.Integer(), nullable=False, server_default="0"),
        _jsonb("context_compaction_json", default="'{}'::jsonb"),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="active"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_assistant_session_scope_id"),
        sa.CheckConstraint("status IN ('active','archived')", name="ck_assistant_session_status"),
        sa.CheckConstraint("summary_revision >= 0", name="ck_assistant_session_summary_revision"),
        sa.CheckConstraint("started_revision_checksum ~ '^[a-f0-9]{64}$'", name="ck_assistant_session_started_checksum"),
    )
    op.create_index("ix_assistant_session_artifact", "assistant_sessions", ["workspace_id", "project_id", "artifact_id", "created_at"])
    op.create_table(
        "assistant_turns",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("workspace_id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("role", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        _jsonb("changed_fields_json", default="'[]'::jsonb"),
        _jsonb("preserved_fields_json", default="'[]'::jsonb"),
        sa.Column("token_count", sa.Integer(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["workspace_id", "project_id", "session_id"], ["assistant_sessions.workspace_id", "assistant_sessions.project_id", "assistant_sessions.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_assistant_turn_scope_id"),
        sa.CheckConstraint("role IN ('user','assistant','system')", name="ck_assistant_turn_role"),
        sa.CheckConstraint("token_count IS NULL OR token_count >= 0", name="ck_assistant_turn_token_count"),
    )
    op.create_index("ix_assistant_turn_session_created", "assistant_turns", ["workspace_id", "project_id", "session_id", "created_at"])
    op.create_table(
        "assistant_edit_proposals",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column("workspace_id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("principal_id", sa.String(length=64), nullable=False),
        sa.Column("session_id", sa.String(length=64), nullable=False),
        sa.Column("artifact_id", sa.String(length=64), nullable=False),
        sa.Column("base_revision_id", sa.String(length=64), nullable=False),
        sa.Column("base_checksum", sa.String(length=64), nullable=False),
        sa.Column("base_revision_number", sa.Integer(), nullable=True),
        _jsonb("proposed_json", default="'{}'::jsonb"),
        _jsonb("patch_json", default="'{}'::jsonb"),
        sa.Column("proposal_checksum", sa.String(length=64), nullable=False),
        sa.Column("idempotency_key", sa.String(length=256), nullable=True),
        sa.Column("request_digest", sa.String(length=64), nullable=True),
        sa.Column("apply_idempotency_key", sa.String(length=256), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="proposed"),
        sa.Column("applied_revision_id", sa.String(length=64), nullable=True),
        sa.Column("applied_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["principal_id"], ["principals.id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["workspace_id", "project_id", "session_id"], ["assistant_sessions.workspace_id", "assistant_sessions.project_id", "assistant_sessions.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_assistant_proposal_scope_id"),
        sa.UniqueConstraint("principal_id", "workspace_id", "project_id", "session_id", "idempotency_key", name="uq_assistant_proposal_idempotency"),
        sa.CheckConstraint("status IN ('proposed','applied','discarded')", name="ck_assistant_proposal_status"),
        sa.CheckConstraint("base_checksum ~ '^[a-f0-9]{64}$'", name="ck_assistant_proposal_base_checksum"),
        sa.CheckConstraint("proposal_checksum ~ '^[a-f0-9]{64}$'", name="ck_assistant_proposal_checksum"),
    )
    op.create_index("ix_assistant_proposal_artifact_created", "assistant_edit_proposals", ["workspace_id", "project_id", "artifact_id", "created_at"])
    op.execute("ALTER TABLE execution_manifests ADD COLUMN IF NOT EXISTS prompt_pin_json JSONB")


def downgrade() -> None:
    # Never silently destroy assistant history during a downgrade.  Operators
    # may explicitly archive/drop these additive tables after export.
    bind = op.get_bind()
    if bind is not None and not context.is_offline_mode():
        for table in ("assistant_edit_proposals", "assistant_turns", "assistant_sessions"):
            if bind.dialect.name == "postgresql":
                count = bind.execute(sa.text(f"SELECT count(*) FROM {table}")).scalar_one()
                if count:
                    raise RuntimeError(f"refusing to drop {table} while assistant history exists")
    op.drop_column("execution_manifests", "prompt_pin_json")
    op.drop_index("ix_assistant_proposal_artifact_created", table_name="assistant_edit_proposals")
    op.drop_table("assistant_edit_proposals")
    op.drop_index("ix_assistant_turn_session_created", table_name="assistant_turns")
    op.drop_table("assistant_turns")
    op.drop_index("ix_assistant_session_artifact", table_name="assistant_sessions")
    op.drop_table("assistant_sessions")
    op.drop_constraint("ck_llm_revision_canonical_checksum", "llm_prompt_revisions", type_="check")
    op.drop_column("llm_prompt_revisions", "assistant_proposal_id")
    op.drop_column("llm_prompt_revisions", "canonical_checksum")
    op.drop_column("llm_prompt_revisions", "canonical_json")
