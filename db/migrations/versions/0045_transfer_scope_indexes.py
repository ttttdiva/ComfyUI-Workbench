"""Add scope-aware indexes for event and gallery read paths."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0045_transfer_scope_indexes"
down_revision: str | None = "0044_case_bundle_request_digest"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Transfer scope index migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.create_index(
        "ix_run_events_scope_sequence",
        "run_events",
        ["workspace_id", "project_id", "sequence"],
        unique=False,
        if_not_exists=True,
    )
    op.create_index(
        "ix_gallery_items_scope_created",
        "gallery_items",
        ["workspace_id", "project_id", "created_at", "id"],
        unique=False,
        if_not_exists=True,
    )


def downgrade() -> None:
    _require_postgres()
    op.drop_index("ix_gallery_items_scope_created", table_name="gallery_items", if_exists=True)
    op.drop_index("ix_run_events_scope_sequence", table_name="run_events", if_exists=True)
