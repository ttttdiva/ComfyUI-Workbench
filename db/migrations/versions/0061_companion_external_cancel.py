"""承認済みconnectionだけを取消可能なv2契約へ明示的に切り替える。"""

import sqlalchemy as sa
from alembic import op

revision = "0061_companion_external_cancel"
down_revision = "0060_companion_session_binding"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("companion_connections", sa.Column("contract_version", sa.String(40), nullable=False,
                                                  server_default="cinegraph-workbench-session/1"))
    op.create_check_constraint("ck_companion_contract", "companion_connections",
                               "contract_version IN ('cinegraph-workbench-session/1','cinegraph-workbench-session/2')")


def downgrade() -> None:
    op.drop_constraint("ck_companion_contract", "companion_connections", type_="check")
    op.drop_column("companion_connections", "contract_version")
