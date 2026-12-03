"""Variation V2 Style比較の計画、セル、冪等な生成試行。"""
from alembic import op

revision = "0046_variation_style_comparison"
down_revision = "0045_transfer_scope_indexes"
branch_labels = None
depends_on = None


def upgrade():
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Style比較は専用PostgreSQLを使用します。")
    op.execute("""CREATE TABLE variation_style_comparisons (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL,
        project_id VARCHAR(64) NOT NULL, principal_id VARCHAR(64) NOT NULL REFERENCES principals(id),
        source_preview_id VARCHAR(64) NOT NULL, source_combination_id VARCHAR(64) NOT NULL,
        derived_preview_id VARCHAR(64) NOT NULL, idempotency_key VARCHAR(256) NOT NULL,
        request_digest VARCHAR(64) NOT NULL CHECK(request_digest ~ '^[a-f0-9]{64}$'),
        plan_json JSONB NOT NULL CHECK(jsonb_typeof(plan_json)='object'),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE(workspace_id,project_id,id), UNIQUE(workspace_id,project_id,principal_id,idempotency_key),
        FOREIGN KEY(workspace_id,project_id) REFERENCES projects(workspace_id,id),
        FOREIGN KEY(workspace_id,project_id,source_preview_id) REFERENCES variation_previews(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,derived_preview_id) REFERENCES variation_previews(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,source_combination_id) REFERENCES variation_combinations(workspace_id,project_id,id)
    )""")
    op.execute("""CREATE INDEX ix_style_comparison_scope_created ON variation_style_comparisons
        (workspace_id,project_id,principal_id,created_at DESC,id DESC)""")
    op.execute("""CREATE TABLE variation_style_cells (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        comparison_id VARCHAR(64) NOT NULL, combination_id VARCHAR(64) NOT NULL,
        style_component_id VARCHAR(64) NOT NULL, style_revision_id VARCHAR(64) NOT NULL,
        ordinal INTEGER NOT NULL CHECK(ordinal>=0 AND ordinal<128),
        UNIQUE(workspace_id,project_id,comparison_id,id), UNIQUE(comparison_id,ordinal),
        FOREIGN KEY(workspace_id,project_id,comparison_id) REFERENCES variation_style_comparisons(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,combination_id) REFERENCES variation_combinations(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,style_component_id) REFERENCES variation_prompt_components(workspace_id,project_id,id),
        FOREIGN KEY(workspace_id,project_id,style_revision_id) REFERENCES variation_prompt_component_revisions(workspace_id,project_id,id)
    )""")
    op.execute("""CREATE TABLE variation_style_attempts (
        id VARCHAR(64) PRIMARY KEY, workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL,
        comparison_id VARCHAR(64) NOT NULL, cell_id VARCHAR(64) NOT NULL,
        ordinal INTEGER NOT NULL CHECK(ordinal>=0), run_id VARCHAR(64),
        attempt_json JSONB NOT NULL CHECK(jsonb_typeof(attempt_json)='object'),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(cell_id,ordinal),
        FOREIGN KEY(workspace_id,project_id,comparison_id,cell_id) REFERENCES variation_style_cells(workspace_id,project_id,comparison_id,id),
        FOREIGN KEY(workspace_id,project_id,run_id) REFERENCES runs(workspace_id,project_id,id)
    )""")
    op.execute("""CREATE TABLE variation_style_operations (
        workspace_id VARCHAR(64) NOT NULL, project_id VARCHAR(64) NOT NULL, comparison_id VARCHAR(64) NOT NULL,
        idempotency_key VARCHAR(256) NOT NULL, request_digest VARCHAR(64) NOT NULL CHECK(request_digest ~ '^[a-f0-9]{64}$'),
        attempt_ids_json JSONB NOT NULL CHECK(jsonb_typeof(attempt_ids_json)='array'),
        created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        PRIMARY KEY(workspace_id,project_id,comparison_id,idempotency_key),
        FOREIGN KEY(workspace_id,project_id,comparison_id) REFERENCES variation_style_comparisons(workspace_id,project_id,id)
    )""")


def downgrade():
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Style比較は専用PostgreSQLを使用します。")
    for table in ("variation_style_operations", "variation_style_attempts", "variation_style_cells", "variation_style_comparisons"):
        op.drop_table(table)
