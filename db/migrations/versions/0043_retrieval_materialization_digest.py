"""Bind retrieval rebuild receipts to their complete case/rollup generation."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0043_retrieval_materialization_digest"
down_revision: str | None = "0042_retrieval_projection_head"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Retrieval materialization digest migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.add_column(
        "retrieval_rebuild_receipts",
        sa.Column("materialization_digest", sa.String(length=64), nullable=True),
    )
    op.execute(
        "ALTER TABLE retrieval_rebuild_receipts "
        "ADD CONSTRAINT ck_retrieval_materialization_digest "
        "CHECK (materialization_digest IS NULL OR materialization_digest ~ '^[a-f0-9]{64}$')"
    )


def downgrade() -> None:
    _require_postgres()
    op.drop_constraint(
        "ck_retrieval_materialization_digest",
        "retrieval_rebuild_receipts",
        type_="check",
    )
    op.drop_column("retrieval_rebuild_receipts", "materialization_digest")
