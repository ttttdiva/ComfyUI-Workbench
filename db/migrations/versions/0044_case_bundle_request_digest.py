"""Bind Case Bundle replay to a stable request digest."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0044_case_bundle_request_digest"
down_revision: str | None = "0043_retrieval_materialization_digest"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Case Bundle request digest migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.add_column(
        "case_bundles",
        sa.Column("request_digest", sa.String(length=64), nullable=True),
    )
    op.execute(
        "ALTER TABLE case_bundles "
        "ADD CONSTRAINT ck_case_bundle_request_digest "
        "CHECK (request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$')"
    )


def downgrade() -> None:
    _require_postgres()
    op.drop_constraint(
        "ck_case_bundle_request_digest",
        "case_bundles",
        type_="check",
    )
    op.drop_column("case_bundles", "request_digest")
