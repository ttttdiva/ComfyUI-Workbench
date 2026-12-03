"""Add durable, project-scoped MOSS image-caption jobs and results.

Revision ID: 0065_moss_caption_jobs
Revises: 0064_character_catalog
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0065_moss_caption_jobs"
down_revision: str | None = "0064_character_catalog"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Missing keys make ``jsonb_typeof(result_json->'absent')`` SQL NULL, and a
# CHECK constraint accepts NULL. CASE returns a real boolean for every input:
# exactly the non-empty string keys long/medium/short, with no extra keys.
# 0066 installs the same predicate on databases that already applied the
# earlier NULL-tolerant expression.
RESULT_TRIPLET_CHECK_SQL = (
    "CASE "
    "WHEN result_json IS NULL THEN TRUE "
    "WHEN jsonb_typeof(result_json) IS DISTINCT FROM 'object' THEN FALSE "
    "WHEN NOT (result_json ? 'long' AND result_json ? 'medium' AND result_json ? 'short') THEN FALSE "
    "WHEN (result_json - 'long' - 'medium' - 'short') IS DISTINCT FROM '{}'::jsonb THEN FALSE "
    "WHEN jsonb_typeof(result_json->'long') IS DISTINCT FROM 'string' "
    "OR jsonb_typeof(result_json->'medium') IS DISTINCT FROM 'string' "
    "OR jsonb_typeof(result_json->'short') IS DISTINCT FROM 'string' THEN FALSE "
    "WHEN COALESCE(length(result_json->>'long'), 0) = 0 "
    "OR COALESCE(length(result_json->>'medium'), 0) = 0 "
    "OR COALESCE(length(result_json->>'short'), 0) = 0 THEN FALSE "
    "ELSE TRUE END"
)


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("MOSS caption migration is PostgreSQL-only")

    op.create_table(
        "moss_caption_jobs",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column("principal_id", sa.String(64), sa.ForeignKey("principals.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("profile_id", sa.String(160), nullable=False),
        sa.Column("model_id", sa.String(512), nullable=False),
        sa.Column("model_revision", sa.String(256), nullable=False),
        sa.Column("prompt_revision", sa.String(64), nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column("idempotency_digest", sa.String(64), nullable=False),
        sa.Column("cancel_requested", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            name="fk_moss_caption_jobs_project",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_moss_caption_jobs_scope_id"),
        sa.UniqueConstraint(
            "workspace_id",
            "project_id",
            "principal_id",
            "idempotency_digest",
            name="uq_moss_caption_jobs_idempotency",
        ),
        sa.CheckConstraint(
            "status IN ('queued','running','succeeded','partial_failed','failed','cancel_requested','cancelled')",
            name="ck_moss_caption_jobs_status",
        ),
        sa.CheckConstraint("request_digest ~ '^[a-f0-9]{64}$'", name="ck_moss_caption_jobs_digest"),
        sa.CheckConstraint("profile_id <> '' AND model_id <> '' AND model_revision <> '' AND prompt_revision <> ''", name="ck_moss_caption_jobs_revisions"),
        sa.CheckConstraint("idempotency_digest ~ '^[a-f0-9]{64}$'", name="ck_moss_caption_jobs_idempotency_digest"),
    )
    op.create_index(
        "ix_moss_caption_jobs_project_updated",
        "moss_caption_jobs",
        ["workspace_id", "project_id", "updated_at"],
    )

    op.create_table(
        "moss_caption_job_items",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column("job_id", sa.String(64), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(24), nullable=False),
        sa.Column("source_id", sa.String(176), nullable=False),
        sa.Column("asset_id", sa.String(64), nullable=False),
        sa.Column("output_version_id", sa.String(64), nullable=True),
        sa.Column("checksum", sa.String(64), nullable=False),
        sa.Column("mime_type", sa.String(64), nullable=False),
        sa.Column("filename_stem", sa.String(120), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("result_json", JSONB, nullable=True),
        sa.Column("error_code", sa.String(64), nullable=True),
        sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("lease_token", sa.String(96), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "job_id"],
            ["moss_caption_jobs.workspace_id", "moss_caption_jobs.project_id", "moss_caption_jobs.id"],
            name="fk_moss_caption_items_job",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "asset_id"],
            ["assets.workspace_id", "assets.project_id", "assets.id"],
            name="fk_moss_caption_items_asset",
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "output_version_id"],
            ["output_versions.workspace_id", "output_versions.project_id", "output_versions.id"],
            name="fk_moss_caption_items_output_version",
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint("workspace_id", "project_id", "id", name="uq_moss_caption_items_scope_id"),
        sa.UniqueConstraint("workspace_id", "project_id", "job_id", "ordinal", name="uq_moss_caption_items_ordinal"),
        sa.UniqueConstraint(
            "workspace_id",
            "project_id",
            "job_id",
            "source_type",
            "source_id",
            name="uq_moss_caption_items_source",
        ),
        sa.CheckConstraint("ordinal >= 0 AND attempt >= 0", name="ck_moss_caption_items_order_attempt"),
        sa.CheckConstraint("source_type IN ('asset','output_version')", name="ck_moss_caption_items_source_type"),
        sa.CheckConstraint(
            "(source_type = 'asset' AND source_id = asset_id AND output_version_id IS NULL) OR "
            "(source_type = 'output_version' AND source_id = output_version_id AND output_version_id IS NOT NULL)",
            name="ck_moss_caption_items_source_identity",
        ),
        sa.CheckConstraint("checksum ~ '^[a-f0-9]{64}$'", name="ck_moss_caption_items_checksum"),
        sa.CheckConstraint("mime_type IN ('image/png','image/jpeg','image/webp')", name="ck_moss_caption_items_mime"),
        sa.CheckConstraint("status IN ('queued','running','succeeded','failed','cancelled')", name="ck_moss_caption_items_status"),
        sa.CheckConstraint(
            "error_code IS NULL OR error_code ~ '^[a-z][a-z0-9_]{0,63}$'",
            name="ck_moss_caption_items_error_code",
        ),
        sa.CheckConstraint(RESULT_TRIPLET_CHECK_SQL, name="ck_moss_caption_items_result_triplet"),
        sa.CheckConstraint(
            "(status = 'succeeded' AND result_json IS NOT NULL AND error_code IS NULL) OR "
            "(status = 'failed' AND result_json IS NULL AND error_code IS NOT NULL) OR "
            "(status IN ('queued','running','cancelled') AND result_json IS NULL AND error_code IS NULL)",
            name="ck_moss_caption_items_result_state",
        ),
        sa.CheckConstraint(
            "(status = 'running' AND lease_token IS NOT NULL AND lease_expires_at IS NOT NULL) OR "
            "(status <> 'running' AND lease_token IS NULL AND lease_expires_at IS NULL)",
            name="ck_moss_caption_items_lease_state",
        ),
    )
    op.create_index(
        "ix_moss_caption_items_claim",
        "moss_caption_job_items",
        ["workspace_id", "project_id", "status", "lease_expires_at", "created_at"],
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("MOSS caption migration is PostgreSQL-only")
    # Drop only the two additive MOSS-owned tables, in FK dependency order.
    op.drop_table("moss_caption_job_items")
    op.drop_table("moss_caption_jobs")
