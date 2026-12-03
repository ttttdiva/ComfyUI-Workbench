"""タグ辞書に取込元メタデータを追加する。"""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0071_tag_dictionary_sources"
down_revision = "0070_prompt_profiles"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("tag_dictionary_entries", sa.Column("sources", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")))
    op.create_check_constraint("ck_tag_dictionary_sources_object", "tag_dictionary_entries", "jsonb_typeof(sources) = 'object'")


def downgrade():
    op.drop_constraint("ck_tag_dictionary_sources_object", "tag_dictionary_entries", type_="check")
    op.drop_column("tag_dictionary_entries", "sources")
