"""Prompt jobにMuse native操作状態を追加する。

llm_prompt_generation_jobs は 0003 が現行 ORM 定義で作るため、新規 DB では列が既に存在する。
その場合は追加を省略する（offline SQL 生成時は従来どおり出力する）。
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0069_muse_native_job_state"
down_revision = "0068_prompt_job_auth_session"
branch_labels = None
depends_on = None

_TABLE = "llm_prompt_generation_jobs"
_COLUMN = "muse_native_state"


def _column_exists(bind: sa.Connection) -> bool:
    try:
        return any(column.get("name") == _COLUMN for column in sa.inspect(bind).get_columns(_TABLE))
    except sa.exc.NoInspectionAvailable:
        return False


def upgrade():
    if _column_exists(op.get_bind()):
        return
    op.add_column(_TABLE, sa.Column(_COLUMN, postgresql.JSONB(), nullable=True))


def downgrade():
    op.drop_column(_TABLE, _COLUMN)
