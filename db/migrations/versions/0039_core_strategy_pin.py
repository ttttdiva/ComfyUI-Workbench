"""Backfill Core strategy/schema pins after the 0038 rollout.

0038 was already applied by some local deployments before the final Core
strategy/source pin fields were added.  This additive revision keeps those
databases restart-safe while remaining a no-op on fresh installs where 0038
created the columns up front.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0039_core_strategy_pin"
down_revision: str | None = "0038_calibration_matrix"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Core strategy pin migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.execute(
        "ALTER TABLE calibration_evidence "
        "ADD COLUMN IF NOT EXISTS schema_version VARCHAR(8) NOT NULL DEFAULT '1', "
        "ADD COLUMN IF NOT EXISTS strategy_profile_checksum VARCHAR(64)"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_calibration_evidence_schema_version' "
        "AND conrelid = 'calibration_evidence'::regclass) THEN "
        "ALTER TABLE calibration_evidence ADD CONSTRAINT ck_calibration_evidence_schema_version CHECK (schema_version = '1'); "
        "END IF; END $$"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_calibration_evidence_strategy_checksum' "
        "AND conrelid = 'calibration_evidence'::regclass) THEN "
        "ALTER TABLE calibration_evidence ADD CONSTRAINT ck_calibration_evidence_strategy_checksum "
        "CHECK (strategy_profile_checksum IS NULL OR strategy_profile_checksum ~ '^[a-f0-9]{64}$'); "
        "END IF; END $$"
    )
    op.execute(
        "ALTER TABLE compose_plans "
        "ADD COLUMN IF NOT EXISTS strategy_profile_id VARCHAR(64), "
        "ADD COLUMN IF NOT EXISTS strategy_profile_checksum VARCHAR(64)"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'fk_compose_plan_strategy_profile' "
        "AND conrelid = 'compose_plans'::regclass) THEN "
        "ALTER TABLE compose_plans ADD CONSTRAINT fk_compose_plan_strategy_profile "
        "FOREIGN KEY (workspace_id, project_id, strategy_profile_id) REFERENCES identity_strategy_profiles (workspace_id, project_id, id) ON DELETE RESTRICT; "
        "END IF; END $$"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_compose_plan_strategy_checksum' "
        "AND conrelid = 'compose_plans'::regclass) THEN "
        "ALTER TABLE compose_plans ADD CONSTRAINT ck_compose_plan_strategy_checksum "
        "CHECK (strategy_profile_checksum IS NULL OR strategy_profile_checksum ~ '^[a-f0-9]{64}$'); "
        "END IF; END $$"
    )


def downgrade() -> None:
    _require_postgres()
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM compose_plans WHERE strategy_profile_id IS NOT NULL OR strategy_profile_checksum IS NOT NULL) "
        "OR EXISTS (SELECT 1 FROM calibration_evidence WHERE schema_version <> '1') THEN "
        "RAISE EXCEPTION 'cannot downgrade Core strategy pins while rows use them'; "
        "END IF; END $$"
    )
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_strategy_checksum")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS fk_compose_plan_strategy_profile")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS strategy_profile_checksum")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS strategy_profile_id")
    op.execute("ALTER TABLE calibration_evidence DROP CONSTRAINT IF EXISTS ck_calibration_evidence_schema_version")
    op.execute("ALTER TABLE calibration_evidence DROP CONSTRAINT IF EXISTS ck_calibration_evidence_strategy_checksum")
    op.execute("ALTER TABLE calibration_evidence DROP COLUMN IF EXISTS strategy_profile_checksum")
    op.execute("ALTER TABLE calibration_evidence DROP COLUMN IF EXISTS schema_version")
