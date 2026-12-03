"""Foundation PostgreSQL schema.

Revision ID: 0001_foundation
Revises:

The foundation owns only the tables that existed when this revision was
introduced.  ``Base.metadata`` also contains later feature tables, so passing
the complete metadata to ``create_all`` would silently pre-create those tables
and make their later revisions attempt duplicate constraints.  Future changes
must use expand/backfill/contract revisions and must not point at AoiTalk
migrations.
"""

from collections.abc import Sequence

from alembic import op

from packages.generation_studio.models import Base

revision: str = "0001_foundation"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


# Keep this historical allowlist deliberately explicit.  The ORM metadata is
# the canonical column/constraint definition for these foundation tables, but
# newer tables belong to their own revisions (0002+).
_FOUNDATION_TABLES = (
    "principals",
    "refresh_token_families",
    "sessions",
    "policy_versions",
    "workspaces",
    "projects",
    "workspace_memberships",
    "project_memberships",
    "assets",
    "asset_derivatives",
    "workflow_definitions",
    "workflow_versions",
    "workflow_capabilities",
    "idempotency_keys",
    "execution_manifests",
    "runs",
    "run_attempts",
    "run_leases",
    "run_events",
    "outbox_events",
    "outputs",
    "output_versions",
    "structured_commands",
    "structured_command_refs",
)


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Foundation schema is PostgreSQL 16 only")
    Base.metadata.create_all(
        bind=bind,
        tables=[Base.metadata.tables[name] for name in _FOUNDATION_TABLES],
        checkfirst=True,
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Foundation schema is PostgreSQL 16 only")
    # Current ORM metadata contains later scoped lineage FKs (and therefore
    # cycles such as runs <-> execution_manifests <-> output_versions).  A
    # metadata ``drop_all`` cannot topologically sort those cycles during a
    # direct downgrade to base.  PostgreSQL CASCADE is the intended downgrade
    # boundary here: all later revisions must already be removed, and any
    # stale dependent constraint is dropped with its foundation owner.
    for table in reversed(_FOUNDATION_TABLES):
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')
