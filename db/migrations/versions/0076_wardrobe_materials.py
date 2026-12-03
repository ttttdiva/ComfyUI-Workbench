"""衣装素材を既存の素材カタログで管理する。"""
from alembic import op

revision = "0076_wardrobe_materials"
down_revision = "0075_shared_character_consumer"
branch_labels = None
depends_on = None

TABLE = "variation_prompt_components"
CONSTRAINT = "ck_variation_prompt_component_material_category"

def upgrade():
    op.drop_constraint(CONSTRAINT, TABLE, type_="check")
    op.create_check_constraint(CONSTRAINT, TABLE, "material_category IS NULL OR material_category IN ('character','style','prop','background','outfit')")

def downgrade():
    # Preserve the selectable outfit role, revisions, and images on downgrade.
    op.execute("UPDATE variation_prompt_components SET material_category = NULL WHERE material_category = 'outfit'")
    op.drop_constraint(CONSTRAINT, TABLE, type_="check")
    op.create_check_constraint(CONSTRAINT, TABLE, "material_category IS NULL OR material_category IN ('character','style','prop','background')")
