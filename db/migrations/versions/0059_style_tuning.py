"""NAI画風探索を専用PostgreSQLへ保存する。"""

from alembic import op

revision = "0059_style_tuning"
down_revision = "0058_bfl_image_receipt"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""CREATE TABLE style_tuning_sessions (
        id varchar(176) PRIMARY KEY,
        workspace_id varchar(176) NOT NULL,
        project_id varchar(176) NOT NULL,
        principal_id varchar(176) NOT NULL,
        state_json jsonb NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(),
        updated_at timestamptz NOT NULL DEFAULT now(),
        FOREIGN KEY (workspace_id,project_id) REFERENCES projects(workspace_id,id),
        FOREIGN KEY (principal_id) REFERENCES principals(id)
    )""")
    op.execute("""CREATE INDEX ix_style_tuning_scope_created ON style_tuning_sessions
        (workspace_id,project_id,principal_id,created_at DESC)""")


def downgrade() -> None:
    op.drop_table("style_tuning_sessions")
