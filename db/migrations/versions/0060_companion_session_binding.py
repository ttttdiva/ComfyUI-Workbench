"""限定CineGraph接続を既存Session/refresh familyへ結び付ける。"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0060_companion_session_binding"
down_revision = "0059_style_tuning"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "companion_connections",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("client_id", sa.String(32), nullable=False),
        sa.Column("principal_id", sa.String(64), sa.ForeignKey("principals.id"), nullable=False, unique=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column("proof_hash", sa.String(64), nullable=False),
        sa.Column("preset_pins", JSONB, nullable=False),
        sa.Column("credential_version", sa.Integer, nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True)),
        sa.Column("rate_window_at", sa.DateTime(timezone=True)),
        sa.Column("rate_count", sa.Integer, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.ForeignKeyConstraint(["workspace_id", "project_id"], ["projects.workspace_id", "projects.id"]),
        sa.CheckConstraint("client_id = 'cinegraph'", name="ck_companion_client"),
        sa.CheckConstraint("credential_version > 0 AND rate_count >= 0", name="ck_companion_version_rate"),
        sa.CheckConstraint("proof_hash ~ '^[a-f0-9]{64}$'", name="ck_companion_proof_hash"),
    )
    op.create_table(
        "companion_session_bindings",
        sa.Column("refresh_family_id", sa.String(64), sa.ForeignKey("refresh_token_families.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("connection_id", sa.String(64), sa.ForeignKey("companion_connections.id"), nullable=False),
        sa.Column("connection_fingerprint", sa.String(64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_companion_session_bindings_connection_id", "companion_session_bindings", ["connection_id"])


def downgrade() -> None:
    op.drop_table("companion_session_bindings")
    op.drop_table("companion_connections")
