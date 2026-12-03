"""限定connectionへ動画workflow/model pinを追加する。"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0062_companion_video"
down_revision = "0061_companion_external_cancel"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column(
        "companion_connections", sa.Column("video_pins", JSONB, nullable=False, server_default="{}")
    )
    op.drop_constraint("ck_companion_contract", "companion_connections", type_="check")
    op.create_check_constraint(
        "ck_companion_contract",
        "companion_connections",
        "contract_version IN ('cinegraph-workbench-session/1','cinegraph-workbench-session/2','cinegraph-workbench-session/3')",
    )


def downgrade():
    op.execute(
        "UPDATE companion_connections SET contract_version='cinegraph-workbench-session/2', credential_version=credential_version+1 WHERE contract_version='cinegraph-workbench-session/3'"
    )
    op.drop_constraint("ck_companion_contract", "companion_connections", type_="check")
    op.create_check_constraint(
        "ck_companion_contract",
        "companion_connections",
        "contract_version IN ('cinegraph-workbench-session/1','cinegraph-workbench-session/2')",
    )
    op.drop_column("companion_connections", "video_pins")
