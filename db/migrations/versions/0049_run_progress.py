"""長時間生成のRun進捗を永続化。fresh schemaと既存DBの両方に対応する。"""

from alembic import op

revision = "0049_run_progress"
down_revision = "0048_creative_memory"
branch_labels = None
depends_on = None


def upgrade():
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Run進捗には専用PostgreSQLが必要です。")
    # 0001はfoundationテーブルを現行ORMから作成するため、fresh schemaには既存の場合がある。
    op.execute("ALTER TABLE runs ADD COLUMN IF NOT EXISTS progress DOUBLE PRECISION NOT NULL DEFAULT 0")
    op.execute("""DO $$ BEGIN
        IF NOT EXISTS (SELECT 1 FROM pg_constraint
            WHERE conrelid = 'runs'::regclass AND conname = 'ck_runs_progress') THEN
            ALTER TABLE runs ADD CONSTRAINT ck_runs_progress CHECK (progress >= 0 AND progress <= 1);
        END IF;
    END $$""")


def downgrade():
    op.execute("ALTER TABLE runs DROP CONSTRAINT IF EXISTS ck_runs_progress")
    op.execute("ALTER TABLE runs DROP COLUMN IF EXISTS progress")
