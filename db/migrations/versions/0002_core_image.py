"""Core Image immutable lineage tables.

The revision intentionally delegates column/constraint creation to the
checked-in SQLAlchemy metadata.  PostgreSQL is the only supported migration
backend; SQLite and sync drivers are rejected by ``database.py``/``env.py``.
"""

from collections.abc import Sequence

from alembic import op

from packages.generation_studio.models import Base

revision: str = "0002_core_image"
down_revision: str | None = "0001_foundation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CORE_TABLES = (
    "comparison_sets",
    "contact_sheets",
    "gallery_items",
    "revisions",
    "evaluations",
    "core_batch_items",
    "core_batches",
    "identity_strategy_profiles",
    "compose_plans",
    "render_profiles",
    "pattern_sets",
    "pattern_versions",
    "patterns",
    "character_identity_versions",
    "character_identity_packs",
)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Core Image schema is PostgreSQL 16 only")
    # ``checkfirst`` permits an operator to resume after a failed deployment
    # and keeps this migration idempotent under the migration lock.
    Base.metadata.create_all(bind=bind, tables=[Base.metadata.tables[name] for name in _CORE_TABLES], checkfirst=True)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Core Image schema is PostgreSQL 16 only")
    # The current ORM metadata contains mutually-referencing identity and
    # pattern tables.  SQLAlchemy cannot topologically sort those cycles for a
    # metadata ``drop_all`` during a direct downgrade.  This revision owns the
    # allowlisted tables, so PostgreSQL CASCADE is the safe boundary and also
    # handles any stale dependent constraint from a resumed deployment.
    for table in reversed(_CORE_TABLES):
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')
