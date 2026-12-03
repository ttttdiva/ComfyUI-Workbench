"""Prompt Profile の設定と部品の自然文を追加する。

projects は 0001_foundation が現行 ORM 定義で作るため、新規 DB では列が既に存在する。
その場合は projects 側の追加を省略する（offline SQL 生成時は従来どおり出力する）。
"""
from alembic import op
import sqlalchemy as sa

revision = "0070_prompt_profiles"
down_revision = "0069_muse_native_job_state"
branch_labels = None
depends_on = None


def _column_exists(bind: sa.Connection, table: str, column: str) -> bool:
    try:
        return any(item.get("name") == column for item in sa.inspect(bind).get_columns(table))
    except sa.exc.NoInspectionAvailable:
        return False


def upgrade():
    op.add_column("variation_prompt_component_revisions", sa.Column("natural_text", sa.Text(), nullable=True))
    if not _column_exists(op.get_bind(), "projects", "prompt_profile_rules_enabled"):
        op.add_column("projects", sa.Column("prompt_profile_rules_enabled", sa.Boolean(), nullable=False, server_default=sa.false()))


def downgrade():
    op.drop_column("projects", "prompt_profile_rules_enabled")
    op.drop_column("variation_prompt_component_revisions", "natural_text")
