"""H3制作metadata/Reference/操作intent。Run・checkpoint状態の複製はしない。"""
from alembic import op

revision = "0047_h3_production"
down_revision = "0046_variation_style_comparison"
branch_labels = None
depends_on = None


def upgrade():
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 Productionは専用PostgreSQLを使用します。")
    op.execute("""CREATE TABLE h3_production_documents (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL, principal_id VARCHAR(64) NOT NULL,
        kind VARCHAR(16) NOT NULL CHECK(kind IN ('production','reference')),
        asset_id VARCHAR(64), revision INTEGER NOT NULL CHECK(revision>0),
        document_json JSONB NOT NULL CHECK(jsonb_typeof(document_json)='object'),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id) REFERENCES projects(workspace_id,id),
        FOREIGN KEY(principal_id) REFERENCES principals(id),
        FOREIGN KEY(workspace_id,project_id,asset_id) REFERENCES assets(workspace_id,project_id,id),
        CHECK((kind='reference' AND asset_id IS NOT NULL) OR (kind='production' AND asset_id IS NULL))
    )""")
    op.execute("""CREATE INDEX ix_h3_production_scope ON h3_production_documents
        (workspace_id,project_id,principal_id,kind,updated_at DESC)""")
    op.execute("""CREATE TABLE h3_production_revisions (
        document_id VARCHAR(64) NOT NULL REFERENCES h3_production_documents(id),
        revision INTEGER NOT NULL CHECK(revision>0), document_json JSONB NOT NULL,
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(document_id,revision)
    )""")
    op.execute("""CREATE TABLE h3_production_operations (
        document_id VARCHAR(64) NOT NULL, idempotency_key VARCHAR(128) NOT NULL,
        workspace_id VARCHAR(64) NOT NULL,project_id VARCHAR(64) NOT NULL,
        run_id VARCHAR(64),operation_json JSONB NOT NULL CHECK(jsonb_typeof(operation_json)='object'),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), PRIMARY KEY(document_id,idempotency_key),
        FOREIGN KEY(workspace_id,project_id,document_id) REFERENCES h3_production_documents(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,run_id) REFERENCES runs(workspace_id,project_id,id)
    )""")


def downgrade():
    for table in ('h3_production_operations','h3_production_revisions','h3_production_documents'):
        op.drop_table(table)
