"""Persist the MiniMax H3 V2 remote-video reconcile receipt.

The remote video executor intentionally reuses the shared ``runs``/lease
tables.  A provider task id is bound before any worker can issue a subsequent
query, and the state/deadline columns let a fresh worker reconcile the same
task without issuing a second paid POST.  The migration is PostgreSQL-only,
idempotent on upgrade, and fails closed on downgrade only for remote-video
lineage, active lifecycle receipts, or provider ids that exceed the historical
revision's 160-character bound.
"""

from collections.abc import Sequence

from alembic import op

revision: str = "0033_minimax_h3_v2_remote_video"
down_revision: str | None = "0032_project_create_idempotency"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


_STATE_SQL = (
    "'submitting','submit_uncertain','queued','submitted','processing',"
    "'succeeded','failed','cancelled'"
)


def _replace_manifest_constraints(*, include_remote_video: bool) -> None:
    """Install the canonical manifest discriminator/ref checks."""

    op.execute(
        "ALTER TABLE execution_manifests "
        "DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_refs"
    )
    op.execute(
        "ALTER TABLE execution_manifests "
        "DROP CONSTRAINT IF EXISTS ck_execution_manifest_executor_kind"
    )
    kinds = "'comfy','remote_image','remote_video'" if include_remote_video else "'comfy','remote_image'"
    remote_kinds = "('remote_image','remote_video')" if include_remote_video else "('remote_image')"
    op.execute(
        "ALTER TABLE execution_manifests ADD CONSTRAINT "
        "ck_execution_manifest_executor_kind "
        f"CHECK (executor_kind IN ({kinds}))"
    )
    op.execute(
        "ALTER TABLE execution_manifests ADD CONSTRAINT "
        "ck_execution_manifest_executor_refs "
        "CHECK ((executor_kind = 'comfy' AND "
        "workflow_definition_id IS NOT NULL AND workflow_version_id IS NOT NULL "
        "AND workflow_hash IS NOT NULL AND compiled_graph_hash IS NOT NULL "
        "AND compiler_version IS NOT NULL AND provider_id IS NULL AND model_id IS NULL) OR "
        f"(executor_kind IN {remote_kinds} AND workflow_definition_id IS NULL "
        "AND workflow_version_id IS NULL AND workflow_hash IS NULL "
        "AND compiled_graph_hash IS NULL AND compiler_version IS NULL "
        "AND provider_id IS NOT NULL AND model_id IS NOT NULL))"
    )


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("MiniMax H3 V2 remote-video migration requires PostgreSQL 16")

    op.execute(
        "ALTER TABLE runs "
        "ADD COLUMN IF NOT EXISTS provider_generation_state VARCHAR(32), "
        "ADD COLUMN IF NOT EXISTS provider_next_reconcile_at TIMESTAMPTZ"
    )
    # MiniMax task handles are opaque and may be 256 characters long.  The
    # original shared Run column was sized for Comfy prompt ids (160); widen
    # it before any worker can bind a provider receipt.  Existing values are
    # preserved verbatim and PostgreSQL's VARCHAR widening is metadata-only.
    op.execute(
        "ALTER TABLE runs ALTER COLUMN provider_generation_id TYPE VARCHAR(256)"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = "
        "'ck_runs_provider_generation_state' AND conrelid = "
        "format('%I.%I', current_schema(), 'runs')::regclass) THEN "
        "ALTER TABLE runs ADD CONSTRAINT ck_runs_provider_generation_state "
        f"CHECK (provider_generation_state IS NULL OR provider_generation_state IN ({_STATE_SQL})); "
        "END IF; END $$"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_runs_provider_reconcile_due "
        "ON runs (workspace_id, project_id, provider_next_reconcile_at) "
        "WHERE provider_next_reconcile_at IS NOT NULL"
    )

    # 0019 historically widened the manifest contract to include remote_video.
    # Databases upgraded through an interrupted/partial path may still carry
    # the old two-kind guard, so reapply both checks as the single canonical
    # head-level contract.
    _replace_manifest_constraints(include_remote_video=True)


def downgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("MiniMax H3 V2 remote-video migration requires PostgreSQL 16")

    # Revision 0032 predates the durable MiniMax lifecycle columns, but it can
    # still contain ordinary legacy provider ids on non-remote-video runs.
    # Refuse only data that 0032 cannot represent: remote-video lineage,
    # lifecycle receipts, or an id that exceeds the historical 160-char bound.
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM runs "
        "WHERE request_json->>'executor_kind' = 'remote_video') THEN "
        "RAISE EXCEPTION 'cannot downgrade remote_video runs to revision 0032'; "
        "END IF; "
        "IF EXISTS (SELECT 1 FROM execution_manifests WHERE executor_kind = 'remote_video') THEN "
        "RAISE EXCEPTION 'cannot downgrade MiniMax remote_video manifests to revision 0032'; "
        "END IF; "
        "IF EXISTS (SELECT 1 FROM runs WHERE provider_generation_state IS NOT NULL "
        "OR provider_next_reconcile_at IS NOT NULL) THEN "
        "RAISE EXCEPTION 'cannot downgrade runs with MiniMax lifecycle receipts to revision 0032'; "
        "END IF; "
        "IF EXISTS (SELECT 1 FROM runs WHERE provider_generation_id IS NOT NULL "
        "AND length(provider_generation_id) > 160) THEN "
        "RAISE EXCEPTION 'cannot narrow provider_generation_id values longer than 160 characters'; "
        "END IF; END $$"
    )
    op.execute("DROP INDEX IF EXISTS ix_runs_provider_reconcile_due")
    op.execute(
        "ALTER TABLE runs ALTER COLUMN provider_generation_id TYPE VARCHAR(160)"
    )
    op.execute("ALTER TABLE runs DROP CONSTRAINT IF EXISTS ck_runs_provider_generation_state")
    op.execute("ALTER TABLE runs DROP COLUMN IF EXISTS provider_next_reconcile_at")
    op.execute("ALTER TABLE runs DROP COLUMN IF EXISTS provider_generation_state")
    # 0019 already historically supported remote_video manifests.  Keep that
    # discriminator/ref contract intact while removing only PC-B columns.
    _replace_manifest_constraints(include_remote_video=True)
