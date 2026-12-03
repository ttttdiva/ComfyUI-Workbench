"""PromptGenerationJobRecordに認証セッション参照(session_id)を追加する。

llm_prompt_generation_jobs は 0003 が現行 ORM 定義で作るため、新規 DB では列が既に存在する。
その場合は追加を省略する（offline SQL 生成時は従来どおり出力する）。
"""

from alembic import op
import sqlalchemy as sa

revision: str = "0068_prompt_job_auth_session"
down_revision: str | None = "0067_private_consumer_grant"
branch_labels = None
depends_on = None

_TABLE = "llm_prompt_generation_jobs"
_COLUMN = "session_id"


def _column_exists(bind: sa.Connection) -> bool:
    try:
        return any(column.get("name") == _COLUMN for column in sa.inspect(bind).get_columns(_TABLE))
    except sa.exc.NoInspectionAvailable:
        return False


def upgrade() -> None:
    if _column_exists(op.get_bind()):
        return
    op.add_column(_TABLE, sa.Column(_COLUMN, sa.String(64), nullable=True))


def downgrade() -> None:
    op.drop_column(_TABLE, _COLUMN)
