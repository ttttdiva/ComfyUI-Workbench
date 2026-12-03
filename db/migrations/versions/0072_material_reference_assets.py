"""プロンプト素材に参照画像とメンション用情報を追加する。"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0072_material_reference_assets"
down_revision = "0071_tag_dictionary_sources"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("variation_prompt_components", sa.Column("material_category", sa.String(16), nullable=True))
    op.add_column("variation_prompt_components", sa.Column("handle", sa.String(64), nullable=True))
    op.add_column(
        "variation_prompt_components",
        sa.Column("aliases_json", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
    )
    op.create_check_constraint(
        "ck_variation_prompt_component_material_category", "variation_prompt_components",
        "material_category IS NULL OR material_category IN ('character','style','prop','background')",
    )
    op.create_check_constraint(
        "ck_variation_prompt_component_aliases_array", "variation_prompt_components",
        "jsonb_typeof(aliases_json) = 'array'",
    )
    op.create_index(
        "uq_variation_prompt_component_scope_handle", "variation_prompt_components",
        ["workspace_id", "project_id", sa.text("lower(handle)")], unique=True,
        postgresql_where=sa.text("handle IS NOT NULL"),
    )
    op.add_column(
        "variation_prompt_component_revisions",
        sa.Column("reference_assets_json", postgresql.JSONB(), nullable=False, server_default=sa.text("'[]'::jsonb")),
    )
    op.add_column(
        "variation_prompt_component_revisions",
        sa.Column("provenance_json", postgresql.JSONB(), nullable=False, server_default=sa.text("'{}'::jsonb")),
    )


def downgrade():
    op.drop_column("variation_prompt_component_revisions", "provenance_json")
    op.drop_column("variation_prompt_component_revisions", "reference_assets_json")
    op.drop_index("uq_variation_prompt_component_scope_handle", table_name="variation_prompt_components")
    op.drop_constraint("ck_variation_prompt_component_aliases_array", "variation_prompt_components", type_="check")
    op.drop_constraint("ck_variation_prompt_component_material_category", "variation_prompt_components", type_="check")
    op.drop_column("variation_prompt_components", "aliases_json")
    op.drop_column("variation_prompt_components", "handle")
    op.drop_column("variation_prompt_components", "material_category")
