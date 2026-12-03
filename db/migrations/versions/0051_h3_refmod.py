"""既存H3制作文書へRefMod成果物を追加する。Run/Queueテーブルは増やさない。"""
from alembic import op

revision = "0051_h3_refmod"
down_revision = "0049_run_progress"
branch_labels = None
depends_on = None


def upgrade():
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("RefModは専用PostgreSQLを使用します。")
    # 0047の無名CHECKはPostgreSQLの自動命名を使っている。
    op.execute("ALTER TABLE h3_production_documents DROP CONSTRAINT h3_production_documents_kind_check")
    op.execute("ALTER TABLE h3_production_documents DROP CONSTRAINT h3_production_documents_check")
    op.execute("""ALTER TABLE h3_production_documents ADD CONSTRAINT h3_production_documents_kind_check
        CHECK(kind IN ('production','reference','refmod'))""")
    op.execute("""ALTER TABLE h3_production_documents ADD CONSTRAINT h3_production_documents_check
        CHECK((kind IN ('reference','refmod') AND asset_id IS NOT NULL)
           OR (kind='production' AND asset_id IS NULL))""")


def downgrade():
    # RefMod文書を破棄するdowngradeは行わず、利用中ならDB制約で停止する。
    op.execute("ALTER TABLE h3_production_documents DROP CONSTRAINT h3_production_documents_kind_check")
    op.execute("ALTER TABLE h3_production_documents DROP CONSTRAINT h3_production_documents_check")
    op.execute("""ALTER TABLE h3_production_documents ADD CONSTRAINT h3_production_documents_kind_check
        CHECK(kind IN ('production','reference'))""")
    op.execute("""ALTER TABLE h3_production_documents ADD CONSTRAINT h3_production_documents_check
        CHECK((kind='reference' AND asset_id IS NOT NULL) OR (kind='production' AND asset_id IS NULL))""")
