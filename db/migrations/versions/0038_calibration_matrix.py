"""Persist typed Calibration / Compatibility Matrix evidence.

Each row is a server-owned snapshot of one identity/pattern/render/model/
workflow/reference-mode combination.  The provenance discriminator makes
estimated and unmeasured cells explicit; only measured rows can carry runtime
receipts, and unmeasured cells are never a publish certificate.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0038_calibration_matrix"
down_revision: str | None = "0037_core_image_execution_binding"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _require_postgres() -> sa.Connection:
    bind = op.get_bind()
    if bind.dialect.name != "postgresql":
        raise RuntimeError("Calibration Matrix migration requires PostgreSQL 16")
    return bind


def upgrade() -> None:
    _require_postgres()
    op.execute(
        "ALTER TABLE identity_strategy_profiles "
        "ADD COLUMN IF NOT EXISTS calibration_evidence_json JSONB NOT NULL DEFAULT '[]'::jsonb"
    )
    op.execute(
        "ALTER TABLE core_batches "
        "ADD COLUMN IF NOT EXISTS request_digest VARCHAR(64)"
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
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_core_batch_request_digest' "
        "AND conrelid = 'core_batches'::regclass) THEN "
        "ALTER TABLE core_batches ADD CONSTRAINT ck_core_batch_request_digest "
        "CHECK (request_digest IS NULL OR request_digest ~ '^[a-f0-9]{64}$'); "
        "END IF; END $$"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'ck_identity_strategy_calibration_evidence' "
        "AND conrelid = 'identity_strategy_profiles'::regclass) THEN "
        "ALTER TABLE identity_strategy_profiles ADD CONSTRAINT ck_identity_strategy_calibration_evidence "
        "CHECK (jsonb_typeof(calibration_evidence_json) = 'array'); "
        "END IF; END $$"
    )
    # Raw guarded DDL keeps an interrupted rollout re-runnable and renders
    # explicit CREATE TABLE IF NOT EXISTS SQL in Alembic offline evidence.
    op.execute(
        """
        CREATE TABLE IF NOT EXISTS calibration_evidence (
            id VARCHAR(64) PRIMARY KEY,
            schema_version VARCHAR(8) NOT NULL DEFAULT '1',
            workspace_id VARCHAR(64) NOT NULL,
            project_id VARCHAR(64) NOT NULL,
            strategy_profile_id VARCHAR(64) NOT NULL,
            strategy_profile_checksum VARCHAR(64),
            identity_version_id VARCHAR(64) NOT NULL,
            identity_version_checksum VARCHAR(64),
            pattern_version_id VARCHAR(64) NOT NULL,
            pattern_version_checksum VARCHAR(64),
            render_profile_id VARCHAR(64) NOT NULL,
            render_profile_binding_checksum VARCHAR(64),
            image_model_selection_id VARCHAR(176) NOT NULL,
            image_model_descriptor_id VARCHAR(176) NOT NULL,
            workflow_definition_id VARCHAR(64) NOT NULL,
            workflow_version_id VARCHAR(64) NOT NULL,
            workflow_key VARCHAR(160) NOT NULL,
            workflow_definition_hash VARCHAR(64) NOT NULL,
            compiled_graph_hash VARCHAR(64) NOT NULL,
            model_checksum VARCHAR(64),
            reference_mode VARCHAR(80) NOT NULL,
            status VARCHAR(16) NOT NULL,
            success BOOLEAN,
            score DOUBLE PRECISION,
            dimensions_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            seed BIGINT,
            output_checksum VARCHAR(64),
            run_id VARCHAR(64),
            manifest_id VARCHAR(64),
            output_version_id VARCHAR(64),
            output_asset_id VARCHAR(64),
            principal_id VARCHAR(64) NOT NULL,
            idempotency_key VARCHAR(256) NOT NULL,
            request_digest VARCHAR(64) NOT NULL,
            evidence_checksum VARCHAR(64) NOT NULL,
            immutable BOOLEAN NOT NULL DEFAULT TRUE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT uq_calibration_evidence_scope_id UNIQUE (workspace_id, project_id, id),
            CONSTRAINT uq_calibration_evidence_idempotency UNIQUE (principal_id, workspace_id, project_id, idempotency_key),
            CONSTRAINT fk_calibration_evidence_scope FOREIGN KEY (workspace_id, project_id)
                REFERENCES projects (workspace_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_calibration_evidence_strategy FOREIGN KEY (workspace_id, project_id, strategy_profile_id)
                REFERENCES identity_strategy_profiles (workspace_id, project_id, id) ON DELETE CASCADE,
            CONSTRAINT fk_calibration_evidence_identity FOREIGN KEY (workspace_id, project_id, identity_version_id)
                REFERENCES character_identity_versions (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_pattern FOREIGN KEY (workspace_id, project_id, pattern_version_id)
                REFERENCES pattern_versions (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_render_profile FOREIGN KEY (workspace_id, project_id, render_profile_id)
                REFERENCES render_profiles (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_workflow_definition FOREIGN KEY (workspace_id, project_id, workflow_definition_id)
                REFERENCES workflow_definitions (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_workflow_version FOREIGN KEY (workspace_id, project_id, workflow_version_id)
                REFERENCES workflow_versions (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_run FOREIGN KEY (workspace_id, project_id, run_id)
                REFERENCES runs (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_manifest FOREIGN KEY (workspace_id, project_id, manifest_id)
                REFERENCES execution_manifests (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_output_version FOREIGN KEY (workspace_id, project_id, output_version_id)
                REFERENCES output_versions (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_output_asset FOREIGN KEY (workspace_id, project_id, output_asset_id)
                REFERENCES assets (workspace_id, project_id, id) ON DELETE RESTRICT,
            CONSTRAINT fk_calibration_evidence_principal FOREIGN KEY (principal_id)
                REFERENCES principals (id) ON DELETE RESTRICT,
            CONSTRAINT ck_calibration_evidence_status CHECK (status IN ('measured','estimated','unmeasured')),
            CONSTRAINT ck_calibration_evidence_schema_version CHECK (schema_version = '1'),
            CONSTRAINT ck_calibration_evidence_strategy_checksum CHECK (strategy_profile_checksum IS NULL OR strategy_profile_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_score CHECK (score IS NULL OR (score >= 0 AND score <= 1)),
            CONSTRAINT ck_calibration_evidence_dimensions CHECK (jsonb_typeof(dimensions_json) = 'object'),
            CONSTRAINT ck_calibration_evidence_seed CHECK (seed IS NULL OR seed >= 0),
            CONSTRAINT ck_calibration_evidence_identity_checksum CHECK (identity_version_checksum IS NULL OR identity_version_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_pattern_checksum CHECK (pattern_version_checksum IS NULL OR pattern_version_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_profile_checksum CHECK (render_profile_binding_checksum IS NULL OR render_profile_binding_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_model_checksum CHECK (model_checksum IS NULL OR model_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_workflow_hash CHECK (workflow_definition_hash ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_compiled_hash CHECK (compiled_graph_hash ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_output_checksum CHECK (output_checksum IS NULL OR output_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_output_ref CHECK (output_checksum IS NULL OR output_version_id IS NOT NULL OR output_asset_id IS NOT NULL),
            CONSTRAINT ck_calibration_evidence_request_digest CHECK (request_digest ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_checksum CHECK (evidence_checksum ~ '^[a-f0-9]{64}$'),
            CONSTRAINT ck_calibration_evidence_immutable CHECK (immutable = TRUE),
            CONSTRAINT ck_calibration_evidence_measured_receipt CHECK (
                status <> 'measured' OR (
                    run_id IS NOT NULL AND success IS NOT NULL AND seed IS NOT NULL AND model_checksum IS NOT NULL
                    AND identity_version_checksum IS NOT NULL AND pattern_version_checksum IS NOT NULL
                    AND render_profile_binding_checksum IS NOT NULL
                )
            ),
            CONSTRAINT ck_calibration_evidence_estimated_no_receipt CHECK (
                status <> 'estimated' OR (success IS NOT NULL AND output_checksum IS NULL AND run_id IS NULL AND manifest_id IS NULL AND output_version_id IS NULL AND output_asset_id IS NULL)
            ),
            CONSTRAINT ck_calibration_evidence_unmeasured_empty CHECK (
                status <> 'unmeasured' OR (
                    success IS NULL AND score IS NULL AND seed IS NULL AND output_checksum IS NULL
                    AND run_id IS NULL AND manifest_id IS NULL AND output_version_id IS NULL AND output_asset_id IS NULL
                    AND dimensions_json = '{}'::jsonb
                )
            )
        )
        """
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_calibration_evidence_matrix "
        "ON calibration_evidence (workspace_id, project_id, identity_version_id, pattern_version_id, render_profile_id)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS ix_calibration_evidence_run "
        "ON calibration_evidence (workspace_id, project_id, run_id)"
    )
    op.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS uq_calibration_evidence_matrix_cell "
        "ON calibration_evidence (workspace_id, project_id, strategy_profile_id, identity_version_id, "
        "pattern_version_id, render_profile_id, image_model_selection_id, image_model_descriptor_id, "
        "workflow_definition_id, workflow_version_id, workflow_key, reference_mode, "
        "COALESCE(model_checksum, ''), COALESCE(seed, -1))"
    )


def downgrade() -> None:
    _require_postgres()
    op.execute(
        "DO $$ BEGIN "
        "IF to_regclass('public.calibration_evidence') IS NOT NULL "
        "AND EXISTS (SELECT 1 FROM calibration_evidence) THEN "
        "RAISE EXCEPTION 'cannot downgrade Calibration Matrix while durable evidence rows exist'; "
        "END IF; END $$"
    )
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM identity_strategy_profiles WHERE calibration_evidence_json <> '[]'::jsonb) THEN "
        "RAISE EXCEPTION 'cannot downgrade Calibration Matrix while strategy evidence snapshots exist'; "
        "END IF; END $$"
    )
    op.execute("DROP INDEX IF EXISTS ix_calibration_evidence_run")
    op.execute("DROP INDEX IF EXISTS ix_calibration_evidence_matrix")
    op.execute("DROP INDEX IF EXISTS uq_calibration_evidence_matrix_cell")
    op.execute("DROP TABLE IF EXISTS calibration_evidence")
    op.execute("ALTER TABLE identity_strategy_profiles DROP CONSTRAINT IF EXISTS ck_identity_strategy_calibration_evidence")
    op.execute("ALTER TABLE identity_strategy_profiles DROP COLUMN IF EXISTS calibration_evidence_json")
    op.execute("ALTER TABLE core_batches DROP CONSTRAINT IF EXISTS ck_core_batch_request_digest")
    op.execute("ALTER TABLE core_batches DROP COLUMN IF EXISTS request_digest")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS ck_compose_plan_strategy_checksum")
    op.execute("ALTER TABLE compose_plans DROP CONSTRAINT IF EXISTS fk_compose_plan_strategy_profile")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS strategy_profile_checksum")
    op.execute("ALTER TABLE compose_plans DROP COLUMN IF EXISTS strategy_profile_id")
