"""通常認証セッションに非公開consumer grantを保持する。

0001_foundation は現行 ORM 定義で foundation 表を作るため、新規 DB ではこの列が
既に存在する。その場合は追加を省略する（offline SQL 生成時は従来どおり出力する）。
"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "0067_private_consumer_grant"
down_revision = "0066_moss_caption_result_triplet"
branch_labels = None
depends_on = None

_TABLE = "sessions"
_COLUMN = "private_consumer_grant"


def _column_exists(bind: sa.Connection) -> bool:
    try:
        return any(column.get("name") == _COLUMN for column in sa.inspect(bind).get_columns(_TABLE))
    except sa.exc.NoInspectionAvailable:
        return False


def upgrade():
    if _column_exists(op.get_bind()):
        return
    op.add_column(_TABLE, sa.Column(_COLUMN, JSONB(), nullable=True))


def downgrade():
    op.drop_column(_TABLE, _COLUMN)
