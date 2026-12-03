"""Repair the scoped asset key required by composite tenant FKs.

Asset IDs are globally opaque, but every cross-table reference also carries
``(workspace_id, project_id)``.  PostgreSQL requires the referenced columns to
be backed by a matching primary/unique key; the original foundation only
declared the global ``assets.id`` primary key.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0015_asset_scope_key"
down_revision: str | None = "0014_h3_bilingual_prompt_editor"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Asset scope-key migration requires PostgreSQL 16")

    # 0001 now creates this key for fresh databases.  The catalog guard keeps
    # the repair idempotent for both those databases and upgrades from an
    # older 0014 schema that reached this revision without the key.
    op.execute(
        """DO $$
        DECLARE existing_oid OID;
        BEGIN
            SELECT c.oid INTO existing_oid
            FROM pg_constraint AS c
            WHERE c.conname = 'uq_assets_scope_id'
              AND c.conrelid = format('%I.%I', current_schema(), 'assets')::regclass;
            IF existing_oid IS NULL THEN
                ALTER TABLE assets ADD CONSTRAINT uq_assets_scope_id
                    UNIQUE (workspace_id, project_id, id);
            ELSIF regexp_replace(lower(pg_get_constraintdef(existing_oid, true)), '[[:space:]]+', ' ', 'g')
                  <> 'unique (workspace_id, project_id, id)' THEN
                ALTER TABLE assets DROP CONSTRAINT uq_assets_scope_id;
                ALTER TABLE assets ADD CONSTRAINT uq_assets_scope_id
                    UNIQUE (workspace_id, project_id, id);
            END IF;
        END $$"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Asset scope-key migration requires PostgreSQL 16")

    # Keep the key in place.  Composite foreign keys introduced by 0010 and
    # later revisions depend on it, and fresh 0001 schemas already contain the
    # same constraint.  Retaining this additive repair makes a downgrade safe
    # instead of failing or weakening tenant isolation.
