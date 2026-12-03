"""Durable worker liveness markers used by the API health projection."""

from collections.abc import Sequence

from alembic import op


revision: str = "0013_worker_heartbeat"
down_revision: str | None = "0012_identity_strategy"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Worker heartbeat migration requires PostgreSQL 16")
    op.execute(
        """CREATE TABLE IF NOT EXISTS worker_heartbeats (
            worker_id VARCHAR(64) PRIMARY KEY,
            observed_at TIMESTAMPTZ NOT NULL,
            generation INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT ck_worker_heartbeat_id
                CHECK (worker_id ~ '^wrk_[A-Za-z0-9_-]{8,60}$')
        )"""
    )
    op.execute(
        """CREATE INDEX IF NOT EXISTS ix_worker_heartbeats_observed_at
        ON worker_heartbeats (observed_at DESC)"""
    )


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        raise RuntimeError("Worker heartbeat migration requires PostgreSQL 16")
    op.execute("DROP TABLE IF EXISTS worker_heartbeats")
