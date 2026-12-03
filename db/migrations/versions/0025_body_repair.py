"""durable Body Repair plan queue and lineage

Revision ID: 0025_body_repair
Revises: 0024_preset_prompt_library
"""

from alembic import context, op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


revision = "0025_body_repair"
down_revision = "0024_preset_prompt_library"
branch_labels = None
depends_on = None


_STATUSES = (
    "detect_queued",
    "detecting",
    "awaiting_target",
    "analyze_queued",
    "analyzing",
    "ready",
    "generating",
    "completed",
    "failed",
)


def upgrade() -> None:
    op.create_table(
        "body_repair_plans",
        sa.Column("id", sa.String(length=176), primary_key=True),
        sa.Column("workspace_id", sa.String(length=176), nullable=False),
        sa.Column("project_id", sa.String(length=176), nullable=False),
        sa.Column("principal_id", sa.String(length=176), nullable=False),

        sa.Column("source_output_version_id", sa.String(length=176), nullable=False),
        sa.Column("source_output_id", sa.String(length=176), nullable=False),
        sa.Column("source_asset_id", sa.String(length=176), nullable=False),
        sa.Column("source_checksum", sa.String(length=64), nullable=False),
        sa.Column("source_width", sa.Integer(), nullable=False),
        sa.Column("source_height", sa.Integer(), nullable=False),

        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="1"),

        sa.Column(
            "persons_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),
        sa.Column("selected_person_index", sa.Integer(), nullable=True),

        sa.Column("observed_mask_asset_id", sa.String(length=176), nullable=True),
        sa.Column("inferred_mask_asset_id", sa.String(length=176), nullable=True),
        sa.Column("auto_mask_asset_id", sa.String(length=176), nullable=True),
        sa.Column("final_mask_asset_id", sa.String(length=176), nullable=True),
        sa.Column("overlay_asset_id", sa.String(length=176), nullable=True),

        sa.Column(
            "cleanup_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "detect_model_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "analyze_model_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "generation_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'{}'::jsonb"),
        ),
        sa.Column(
            "warnings_json",
            postgresql.JSONB(astext_type=sa.Text()),
            nullable=False,
            server_default=sa.text("'[]'::jsonb"),
        ),

        sa.Column("repair_run_id", sa.String(length=176), nullable=True),
        sa.Column("result_output_version_id", sa.String(length=176), nullable=True),

        sa.Column("error_code", sa.String(length=80), nullable=True),
        sa.Column("error_message", sa.String(length=320), nullable=True),

        sa.Column("lease_owner", sa.String(length=176), nullable=True),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("fencing_token", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("attempt", sa.Integer(), nullable=False, server_default="0"),

        sa.Column("create_idempotency_key", sa.String(length=256), nullable=False),
        sa.Column("create_request_digest", sa.String(length=64), nullable=False),

        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),

        sa.CheckConstraint(
            "status IN (" + ",".join(repr(value) for value in _STATUSES) + ")",
            name="ck_body_repair_status",
        ),
        sa.CheckConstraint("revision >= 1", name="ck_body_repair_revision"),
        sa.CheckConstraint("source_width > 0", name="ck_body_repair_source_width"),
        sa.CheckConstraint("source_height > 0", name="ck_body_repair_source_height"),
        sa.CheckConstraint("fencing_token >= 0", name="ck_body_repair_fencing"),
        sa.CheckConstraint("attempt >= 0", name="ck_body_repair_attempt"),

        sa.ForeignKeyConstraint(
            ["source_output_version_id"],
            ["output_versions.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["source_output_id"],
            ["outputs.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["source_asset_id"],
            ["assets.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["observed_mask_asset_id"],
            ["assets.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["inferred_mask_asset_id"],
            ["assets.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["auto_mask_asset_id"],
            ["assets.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["final_mask_asset_id"],
            ["assets.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["overlay_asset_id"],
            ["assets.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["repair_run_id"],
            ["runs.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["result_output_version_id"],
            ["output_versions.id"],
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "workspace_id",
            "project_id",
            "principal_id",
            "create_idempotency_key",
            name="uq_body_repair_create_idempotency",
        ),
    )

    op.create_index(
        "ix_body_repair_claim",
        "body_repair_plans",
        ["workspace_id", "project_id", "status", "created_at"],
    )
    op.create_index(
        "ix_body_repair_source_output_version",
        "body_repair_plans",
        ["workspace_id", "project_id", "source_output_version_id"],
    )
    op.create_index(
        "ix_body_repair_run",
        "body_repair_plans",
        ["repair_run_id"],
    )


def downgrade() -> None:
    if not context.is_offline_mode():
        connection = op.get_bind()
        if connection is None:
            raise RuntimeError("Body Repair requires a live database connection")
        count = connection.execute(
            sa.text("SELECT count(*) FROM body_repair_plans")
        ).scalar_one()

        if count:
            raise RuntimeError(
                "refusing to drop body_repair_plans while durable repair history exists"
            )

    op.drop_index("ix_body_repair_run", table_name="body_repair_plans")
    op.drop_index(
        "ix_body_repair_source_output_version",
        table_name="body_repair_plans",
    )
    op.drop_index("ix_body_repair_claim", table_name="body_repair_plans")
    op.drop_table("body_repair_plans")
