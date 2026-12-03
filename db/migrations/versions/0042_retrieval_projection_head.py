"""Add a project-scoped active head for retrieval generations."""

from collections.abc import Sequence

from alembic import op
import sqlalchemy as sa


revision: str = "0042_retrieval_projection_head"
down_revision: str | None = "0041_binding_model_checksum"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Retrieval projection head migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.create_table(
        "retrieval_projection_heads",
        sa.Column("workspace_id", sa.String(length=64), nullable=False),
        sa.Column("project_id", sa.String(length=64), nullable=False),
        sa.Column("active_receipt_id", sa.String(length=64), nullable=True),
        sa.Column("projection_hash", sa.String(length=64), nullable=True),
        sa.Column("generation", sa.BigInteger(), nullable=False, server_default=sa.text("0")),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.PrimaryKeyConstraint("workspace_id", "project_id", name="pk_retrieval_projection_head"),
        sa.ForeignKeyConstraint(
            ["workspace_id", "project_id"],
            ["projects.workspace_id", "projects.id"],
            ondelete="CASCADE",
        ),
        sa.CheckConstraint(
            "projection_hash IS NULL OR projection_hash ~ '^[a-f0-9]{64}$'",
            name="ck_retrieval_head_hash",
        ),
        sa.CheckConstraint("generation >= 0", name="ck_retrieval_head_generation"),
    )


def downgrade() -> None:
    _require_postgres()
    op.drop_table("retrieval_projection_heads")
