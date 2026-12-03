"""Persist the optional server-attested Comfy model digest in the crosswalk."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0041_binding_model_checksum"
down_revision: str | None = "0040_core_batch_output_version"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Render Profile binding attestation migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.execute(
        "ALTER TABLE render_profile_image_bindings "
        "ADD COLUMN IF NOT EXISTS model_checksum VARCHAR(64)"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_render_profile_image_binding_model_checksum' "
        "AND conrelid = 'render_profile_image_bindings'::regclass) THEN "
        "ALTER TABLE render_profile_image_bindings ADD CONSTRAINT ck_render_profile_image_binding_model_checksum "
        "CHECK (model_checksum IS NULL OR model_checksum ~ '^[a-f0-9]{64}$'); "
        "END IF; END $$"
    )


def downgrade() -> None:
    _require_postgres()
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM render_profile_image_bindings WHERE model_checksum IS NOT NULL) THEN "
        "RAISE EXCEPTION 'cannot downgrade binding model attestation while rows use it'; "
        "END IF; END $$"
    )
    op.execute("ALTER TABLE render_profile_image_bindings DROP CONSTRAINT IF EXISTS ck_render_profile_image_binding_model_checksum")
    op.execute("ALTER TABLE render_profile_image_bindings DROP COLUMN IF EXISTS model_checksum")
