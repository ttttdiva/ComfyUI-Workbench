"""Persist project-create idempotency receipts at the workspace boundary.

The generic ``idempotency_keys`` table requires an existing project scope and
therefore cannot safely represent a request whose target project is being
created.  This additive table stores the principal/workspace key, request
digest, and resulting project in the same transaction as the project and its
owner membership.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "0032_project_create_idempotency"
down_revision: str | None = "0031_canvas_agent_apply_reservation"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Project-create idempotency migration requires PostgreSQL 16")
    op.create_table(
        "project_create_idempotency",
        sa.Column("id", sa.String(length=64), primary_key=True),
        sa.Column(
            "principal_id",
            sa.String(length=64),
            sa.ForeignKey("principals.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "workspace_id",
            sa.String(length=64),
            sa.ForeignKey("workspaces.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("key", sa.String(length=256), nullable=False),
        sa.Column("request_digest", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.text("now()")),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint(
            "principal_id",
            "workspace_id",
            "key",
            name="uq_project_create_idempotency_scope_key",
        ),
        sa.UniqueConstraint(
            "workspace_id",
            "project_id",
            "id",
            name="uq_project_create_idempotency_scope_id",
        ),
        sa.CheckConstraint(
            "key ~ '^[A-Za-z0-9][A-Za-z0-9._:-]{7,255}$'",
            name="ck_project_create_idempotency_key",
        ),
        sa.CheckConstraint(
            "request_digest ~ '^[a-f0-9]{64}$'",
            name="ck_project_create_idempotency_digest",
        ),
    )


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Project-create idempotency migration requires PostgreSQL 16")
    op.drop_table("project_create_idempotency")
