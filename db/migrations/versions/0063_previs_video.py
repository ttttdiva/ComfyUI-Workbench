"""プレビズ制作候補を既存Run/Assetへ接続する。"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0063_previs_video"
down_revision = "0062_companion_video"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "previs_video_sessions",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column(
            "principal_id",
            sa.String(64),
            sa.ForeignKey("principals.id", ondelete="RESTRICT"),
            nullable=False,
        ),
        sa.Column("idempotency_key", sa.String(256), nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column("revision", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("document_json", JSONB, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="RESTRICT",
        ),
        sa.UniqueConstraint(
            "workspace_id", "project_id", "id", name="uq_previs_session_scope_id"
        ),
        sa.UniqueConstraint(
            "principal_id",
            "workspace_id",
            "project_id",
            "idempotency_key",
            name="uq_previs_session_idempotency",
        ),
        sa.CheckConstraint("revision > 0", name="ck_previs_session_revision"),
    )
    op.create_index(
        "ix_previs_session_scope_updated",
        "previs_video_sessions",
        ["workspace_id", "project_id", "updated_at"],
    )
    op.create_table(
        "previs_video_stages",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("workspace_id", sa.String(64), nullable=False),
        sa.Column("project_id", sa.String(64), nullable=False),
        sa.Column("session_id", sa.String(64), nullable=False),
        sa.Column("stage", sa.String(16), nullable=False),
        sa.Column("request_digest", sa.String(64), nullable=False),
        sa.Column("dependency_digest", sa.String(64), nullable=False),
        sa.Column("run_id", sa.String(64), nullable=True),
        sa.Column("output_version_id", sa.String(64), nullable=True),
        sa.Column("depth_stage_id", sa.String(64), nullable=True),
        sa.Column("snapshot_json", JSONB, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.func.now(),
        ),
        sa.UniqueConstraint(
            "workspace_id", "project_id", "id", name="uq_previs_stage_scope_id"
        ),
        sa.UniqueConstraint(
            "workspace_id", "project_id", "run_id", name="uq_previs_stage_run"
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "session_id"],
            [
                "previs_video_sessions.workspace_id",
                "previs_video_sessions.project_id",
                "previs_video_sessions.id",
            ],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "run_id"],
            ["runs.workspace_id", "runs.project_id", "runs.id"],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "output_version_id"],
            [
                "output_versions.workspace_id",
                "output_versions.project_id",
                "output_versions.id",
            ],
            ondelete="RESTRICT",
        ),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id", "depth_stage_id"],
            [
                "previs_video_stages.workspace_id",
                "previs_video_stages.project_id",
                "previs_video_stages.id",
            ],
            ondelete="RESTRICT",
        ),
        sa.CheckConstraint(
            "stage IN ('previs','depth','final')", name="ck_previs_stage_kind"
        ),
    )
    op.create_index(
        "ix_previs_stage_dependencies",
        "previs_video_stages",
        ["workspace_id", "project_id", "session_id", "dependency_digest"],
    )


def downgrade():
    # 永続中間素材・Runは削除しない。制作metadataだけをoperator明示downgradeで外す。
    op.drop_table("previs_video_stages")
    op.drop_table("previs_video_sessions")
