"""Canonical autosaved MiniMax H3 Director drafts.

Draft intent is mutable and scoped; immutable H3 revisions continue to live
in ``h3_revisions``.  The unique principal/scope key gives every workspace a
single reloadable canonical draft without using browser localStorage.
"""

from collections.abc import Sequence

from alembic import op


revision: str = "0018_h3_director_draft"
down_revision: str | None = "0017_remote_image_executor"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 Director draft migration requires PostgreSQL 16")
    op.execute(
        """CREATE TABLE IF NOT EXISTS h3_director_drafts (
            id VARCHAR(64) PRIMARY KEY,
            principal_id VARCHAR(64) NOT NULL REFERENCES principals(id) ON DELETE RESTRICT,
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            schema_version INTEGER NOT NULL DEFAULT 1 CHECK (schema_version >= 1),
            draft_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            checksum VARCHAR(64) NOT NULL CHECK (checksum ~ '^[a-f0-9]{64}$'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            FOREIGN KEY (workspace_id, project_id) REFERENCES projects(workspace_id, id) ON DELETE CASCADE,
            UNIQUE (workspace_id, project_id, id),
            UNIQUE (principal_id, workspace_id, project_id)
        )"""
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_h3_director_drafts_scope_updated "
        "ON h3_director_drafts (workspace_id, project_id, updated_at DESC)"
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("H3 Director draft migration requires PostgreSQL 16")
    op.execute("DROP TABLE IF EXISTS h3_director_drafts")
